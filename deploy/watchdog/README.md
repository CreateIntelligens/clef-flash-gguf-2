# Clef Flash watchdog

每分鐘檢查 llama 的 `/health`，再各打一次 llama 與 API 的推論探針。`CLEF_LLAMA_PROBE` 預設為 `auto`：先對 llama 打 `/v1/systemone`，若回 404（例如 Gemma 4 E4B 等生成式模型）即改打 `POST /v1/chat/completions`（簡短 user 訊息、`max_tokens: 1`、`logprobs: true`、`top_logprobs: 5`、`chat_template_kwargs.enable_thinking: false`，以 HTTP 200 且 `choices` 與 `top_logprobs` 皆非空為成功），並將偵測結果記在 `state.json` 供後續輪次直接使用；也可明確鎖定為 `systemone` 或 `chat`。API 探針一律打 `/v1/systemone`（帶 `X-Clef-Probe: 1`），並嚴格檢查 `answers.route.choice` 屬於 smoke criteria 選項且 `answers.urgent.noul` 為 0–1 有限數值。兩種模式共用相同的「載入中」（HTTP 503 載入訊息）判定。watchdog 以 root 執行，Telegraf 只讀結果檔。

## 安裝與試跑

在部署主機上從 repo 根目錄執行。預設為 dry-run，先和原有的每日重啟並行觀察數天。

```sh
sudo install -o root -g root -m 0755 deploy/watchdog/clef_flash_watchdog.py /usr/local/bin/clef_flash_watchdog.py
sudo install -o root -g root -m 0644 deploy/watchdog/clef-flash-watchdog.service /etc/systemd/system/
sudo install -o root -g root -m 0644 deploy/watchdog/clef-flash-watchdog.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start clef-flash-watchdog.service
sudo systemctl enable --now clef-flash-watchdog.timer
sudo journalctl -u clef-flash-watchdog.service -n 20
```

確認第一輪已產生 `/var/lib/clef-flash-watchdog/metrics.influx`，再加入 Telegraf 設定。指標檔可供一般使用者讀取。設定與狀態目錄應由 root 管理。如果改 `CLEF_STATE_DIR`，也要修改 Telegraf 的檔案路徑，讓 Telegraf 可經過該目錄讀取檔案。

```sh
sudo install -o root -g root -m 0644 deploy/watchdog/telegraf-clef.conf /etc/telegraf/telegraf.d/telegraf-clef.conf
sudo systemctl restart telegraf
sudo journalctl -u telegraf -n 20
```

每輪會以原子寫入更新 `state.json` 和 `metrics.influx`。指標帶有取樣時間，可用時間戳確認資料仍在更新。探針耗時及重啟結果可在 watchdog 的 journal 查看。

## 判定與復原

- 三個探針都成功為 `ok`。llama 明確回 503 載入訊息，或 llama 有探針失敗且 API 回 503 上游載入訊息時，記為 `loading`。連續載入達 `CLEF_MAX_LOADING_SECONDS`（預設 1200 秒）後改記為 `llama_fail`，開始累計失敗。退出載入狀態會清除起始時間。確認 llama 已重新啟動時，新的載入重新計時。
- 其他失敗若遇到任一容器啟動未滿 900 秒，記為 `grace`。`ok`、`loading` 與 `grace` 都會重置連續失敗數。其餘情形下，llama 健康或直接推論失敗為 `llama_fail`，先重啟 llama。只有 API 推論失敗則為 `api_fail`，只重啟 API。預設連續三輪失敗才考慮動作。容器身分或啟動時間無法確認時，暫緩動作。
- llama 重啟後，後續輪次暫停兩個推論探針，最多等待 600 秒。確認同一容器已重新啟動且 `/health` 回 200（若有 Docker healthcheck，也要為 healthy），才重啟 API。等待逾時，或發現容器被換掉或 API 已重啟，就結束這次復原。
- 同一輪復原的 llama 與 API 合計一次。先寫入額度再送重啟，命令失敗或逾時也會占用一次。預設相隔至少 900 秒，滾動 24 小時最多三次，額度用完時每輪記 `CRIT`。已預留的那次復原仍可完成其 API 步驟。
- dry-run 會記 `would_restart`，以獨立的模擬額度計算冷卻與上限。切換模式會重置失敗累計並結束等待中的復原。保留狀態檔才能保留兩種模式各自的重啟紀錄。

健康、llama 直接推論、API 推論的逾時依序為 5、10、15 秒。加上兩次 Docker inspect、同一輪至多一次重啟、slots 與 GPU 採樣，逾時預算合計 52 秒，service 上限為 55 秒。

`clef_watchdog` 記錄狀態、探針延遲（毫秒）、llama 直接推論的成功與否、連續失敗數、重啟計數、dry-run、CRIT 與模擬動作。等待 llama 就緒時，略過兩個推論探針的欄位。`clef_runtime` 記錄 slots、其他行程顯存，以及各容器的健康狀態、uptime、cgroup 匿名記憶體與顯存。採樣失敗的欄位會略過。tag 只有 `dry_run` 與容器名。

## 切換為實際重啟

觀察 dry-run 的 `would_restart`、探針延遲及啟動寬限是否符合實際狀況。確認後，先停用原排程，避免同時由兩個機制重啟容器。

```sh
sudo systemctl stop clef-flash-watchdog.timer clef-flash-watchdog.service
sudo systemctl disable --now clef-flash-restart.timer
sudo systemctl edit clef-flash-watchdog.service
```

確認原本的 `clef-flash-restart.service` 已執行完畢。在 override 填入以下設定。其他環境變數的預設值見 service。探針預設走 IPv4 loopback 的 18080 與 18100，可直接覆寫。

```ini
[Service]
Environment=CLEF_WATCHDOG_DRY_RUN=0
# 預設 CLEF_LLAMA_PROBE=auto 會自動偵測 systemone / chat；如需手動鎖定可加：
# Environment=CLEF_LLAMA_PROBE=chat
```

```sh
sudo systemctl start clef-flash-watchdog.timer
sudo journalctl -u clef-flash-watchdog.service -f
```

## 停用與回滾

需要暫停維護時，依序停用 timer 並停止正在執行的輪次。

```sh
sudo systemctl disable --now clef-flash-watchdog.timer
sudo systemctl stop clef-flash-watchdog.service
```

要恢復原本的每日重啟，執行 `sudo systemctl enable --now clef-flash-restart.timer`。要讓 watchdog 回到 dry-run，將 override 的 `CLEF_WATCHDOG_DRY_RUN` 設為 `1`，再啟用 watchdog timer。要移除 Telegraf 的檔案監控，將這次安裝的 `telegraf-clef.conf` 移出 `telegraf.d` 並重啟 Telegraf。
