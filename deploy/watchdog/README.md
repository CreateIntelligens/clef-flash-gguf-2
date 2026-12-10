# Clef Flash watchdog

每分鐘檢查 llama 的 `/health`，並透過 API 的 `/v1/systemone` 跑一次模型切換工具的 smoke test。推論帶有 `X-Clef-Probe: 1`，現行 API 仍會把它計入推論流量。watchdog 以 root 執行，Telegraf 只讀結果檔。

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

- 兩個探針成功為 `ok`。任一探針明確回傳 503 載入訊息為 `loading`。其他失敗若有容器啟動未滿 900 秒，記為 `grace`。這三種狀態都重置連續失敗數。
- 其餘失敗依 llama 健康探針判定為 `llama_fail` 或 `api_fail`。預設連續三輪失敗才考慮重啟。llama 健康檢查失敗，或同一段失敗中出現過 llama 回 200 但推論探針失敗，都先重啟 llama。這也涵蓋 API 連線失敗，所以 dry-run 期間應核對失敗來源。容器身分或啟動時間無法確認時，暫緩動作。
- llama 重啟後，後續輪次暫停推論，最多等待 600 秒。確認同一容器已重新啟動且 `/health` 回 200（若有 Docker healthcheck，也要為 healthy），才重啟 API。等待逾時，或發現容器被換掉或 API 已重啟，就結束這次復原。
- 同一輪復原的 llama 與 API 合計一次。先寫入額度再送重啟，命令失敗或逾時也會占用一次。預設相隔至少 900 秒，滾動 24 小時最多三次，額度用完時每輪記 `CRIT`。已預留的那次復原仍可完成其 API 步驟。
- dry-run 會記 `would_restart`，以獨立的模擬額度計算冷卻與上限。切換模式會重置失敗累計並結束等待中的復原。保留狀態檔才能保留兩種模式各自的重啟紀錄。

`clef_watchdog` 記錄狀態、探針延遲（毫秒）、連續失敗數、重啟計數、dry-run、CRIT 與模擬動作。`clef_runtime` 記錄 slots、其他行程顯存，以及各容器的健康狀態、uptime、cgroup 匿名記憶體與顯存。採樣失敗的欄位會略過。tag 只有 `dry_run` 與容器名。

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
