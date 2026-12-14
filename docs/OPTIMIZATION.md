# Clef-Flash 優化：現況盤點與計畫

範圍：私有主機上 RTX A4000 的 GPU 版，對外網域 `clef.create360.ai`。
盤點日期：2026-12-10，全部為唯讀量測，未動任何正式服務。

狀態：Draft。第 2 項（監控與健康檢查）計畫待確認；第 3–5 項只記錄盤點時順帶看到的事實。

這個 repo 是公開的：客戶來源、監控端點位址與憑證位置不寫在這裡。

## 1. 現況（已驗證）

每一條後面的括號是驗證方式。

### 執行中的容器

| 容器 | 映像 | 對外 | 備註 |
| --- | --- | --- | --- |
| `clef-flash-api` | `local/clef-flash-api:1.0.3-async-pool`（`sha256:b86c2721c8ea…`） | loopback `18100` 與主機私網 IP `18100` → 8000 | `unless-stopped`，無記憶體限制，網路 `clef-flash-api` |
| `clef-flash-service` | `ghcr.io/ggml-org/llama.cpp:server-cuda13`（`sha256:749c3f746ad6…`，llama.cpp b11561） | loopback `18080` → 8080 | `unless-stopped`，同一網路，`--gpus all` |

（`docker ps`、`docker inspect`、`ss -ltn`）

- 兩個容器都是 `docker run`／`docker create` 起的，沒有 compose 檔，也沒有 label。
- 實際模型是 `clef`（`Cloudflare_clef-flash-Q4_K_M.gguf` + `mmproj-Cloudflare_clef-flash-f16.gguf`），不是 README 寫的 D3。（`clef-model-switch status`、`/v1/models`）
- llama 參數：`--ctx-size 16384 --parallel 2`（每個 slot 8192）、`--batch-size 4096 --ubatch-size 4096 --threads 16 --n-gpu-layers 99`。（`docker inspect`、`/slots`）
- llama 容器的 GPU 用的是舊式 `--gpus all`（`DeviceRequests`，runtime `runc`），不是 CDI。這類容器在 `systemd daemon-reload` 後可能失去 GPU 權限，而 llama 的 `/health` 不一定反映得出來，只有真的推論才會失敗。（`docker inspect`）
- 執行中 `/app/main.py`、`requirements.txt` 與 repo 的 `clef-flash-api/` 以及主機上的舊工作目錄完全相同（sha256 前綴 `252c3e6332d9`、`8d5a5c9a824e`）。`Dockerfile` 兩邊也相同。（`docker cp` 後比對）
- 但映像裡還有一份 `/app/api_server.py`，與 repo 根目錄的 `api_server.py` 不同：遙測目標、`HOST_NAME` 預設值不同，遙測憑證也寫在這份檔案裡。`main.py` 啟動時 import 它取得遙測預設值，所以遙測能運作全靠這份不在 repo 的檔案。（`diff`）
- `Dockerfile` 是 `FROM local/clef-flash-api:1.0.1-telemetry` 再覆蓋 `main.py`，基底映像只存在本機，換機器無法重建。

### 目前的啟動參數（由 `docker inspect` 還原）

```sh
docker create --name clef-flash-service --network clef-flash-api \
  --restart=unless-stopped --gpus all \
  -p 127.0.0.1:18080:8080 \
  -v /home/human/models/clef-flash-q4km:/models:ro \
  ghcr.io/ggml-org/llama.cpp:server-cuda13 \
  -m /models/Cloudflare_clef-flash-Q4_K_M.gguf \
  --mmproj /models/mmproj-Cloudflare_clef-flash-f16.gguf \
  --host 0.0.0.0 --port 8080 --ctx-size 16384 \
  --batch-size 4096 --ubatch-size 4096 --threads 16 \
  --parallel 2 --n-gpu-layers 99

docker run -d --name clef-flash-api --network clef-flash-api \
  --restart=unless-stopped \
  -p 127.0.0.1:18100:8000 -p <主機私網 IP>:18100:8000 \
  -v /usr/share/nginx/html:/acme-root:ro \
  -e LLAMA_SERVER_URL=http://clef-flash-service:8080 \
  -e HOST_NAME=<主機私網 IP> \
  local/clef-flash-api:1.0.3-async-pool
```

`clef-flash-service` 的參數與 `clef-model-switch` 的 `create_target` 一致。API 的 healthcheck 來自映像本身，不在 run 參數裡。

### 資源

- GPU：A4000 16 GiB，量測當下用 9177 MiB；`llama-server` 7494 MiB，另一個 openVman 端的 Python 行程 1660 MiB。（`nvidia-smi`）
- `clef-flash-service` 容器記憶體 10.41 GiB、`clef-flash-api` 49.6 MiB（API 已跑 12 小時，單一取樣）。（`docker stats`）
- 主機 RAM 94 GiB，可用約 67 GiB。

### 流量（2026-12-10 00:00–16:27 CST）

- 經 nginx 的 `POST /v1/systemone`：26,682 次；容器端同時段：26,670 次。兩者幾乎相等，代表今天沒有可見的流量繞過 nginx 直連 `18100`。（nginx access log 對比 `docker logs`）
- 幾乎全部來自同一個客戶（UA `node`），其餘是零星 `python-requests` 與掃描。
- 尖峰 12 時約 6,000 次／小時（約 1.7 rps 平均）。
- 過去 24 小時容器端：`/v1/systemone` 200 共 56,279 次、500 共 10 次；`/health` 2,848 次（自身 healthcheck）；另有 `.env`、`xmlrpc.php` 等掃描打進 API 回 404。
- 容器日誌看到的來源都是 docker bridge 閘道 `172.29.0.1`：本機 nginx 轉來的，以及從其他容器打主機私網 IP 的（實測），都長這樣。uvicorn 也沒信任 nginx 的 `X-Forwarded-For`，所以 API 端分不出真實客戶與直連。

### 錯誤

- 10 次 500 全部是同一個原因：請求內容含落單的 UTF-16 代理字元（`\ud83d`，半個 emoji，位置約在第 1020 字），`main.py:447` 送往 llama 時 `UnicodeEncodeError` 沒被攔住。推測是客戶端把文字截在 emoji 中間（未證實）。（traceback 統計）
- 這類未攔住的例外不會走 `queue_telemetry`，所以遙測裡的 5xx 計數偏少。
- `Telemetry error:`（訊息空白）過去 24 小時 188 次，其中 144 次集中在 12 時（CST）尖峰。訊息空白符合 httpx 逾時的樣子，但未證實。
- 因此請求數與錯誤數不能以 API 遙測為準；層 B 之後以 nginx log 為準。

### 既有監控

- API 每個 `/v1/systemone` 請求推一筆 `clef_inference` 到內部 InfluxDB：狀態碼、延遲、input tokens、題數。（`docker exec` 確認憑證已載入、目標可連）
- 主機 Telegraf 每 10 秒推 cpu/mem/disk/net 與整張 GPU 的 `gpu_metrics`（只有整卡用量，沒有每個行程的顯存）。沒有 docker input。
- llama `/metrics` 回 501（沒開 `--metrics`）；`/slots` 可用。API 沒有 `/metrics`。
- clef 的 nginx vhost 用預設 `main` log 格式，沒有 `request_time`／`upstream_response_time`。
- openVman 有自己的 Prometheus／Grafana，抓的是 openVman 服務，不在本範圍。

### 每日重啟

- `clef-flash-restart.timer`（2026-11-17 建立）每天 04:30 跑 `/usr/local/bin/restart-clef-flash.sh`：llama 不健康才先重啟它，接著一定重啟 API，再看 `/openapi.json` 是否 200。
- 2026-11-17 起共 24 次，每次 llama 都是 healthy、API 都 3 秒內回來，沒有任何 WARNING。（`journalctl -u clef-flash-restart.service`）
- timer 建立兩天後（11-19）的 commit `589ca42` 修了 async 遙測、獨立 health 連線池與背壓。

### 2026-12-10 主機中斷

儲存設備被誤重設，系統碟 I/O 卡死，主機強制重開並跑了 fsck。以下時間為 CST，依 nginx access log、兩個容器的日誌與 `journalctl -b -u docker -u containerd` 重建。

| 時間 | 事件 |
| --- | --- |
| 16:30:00 | llama 容器日誌最後一行（之後的日誌沒寫進磁碟，請求其實還在處理） |
| 16:43:31 | nginx 記到最後一個 200 |
| 16:43–17:26 | 主機無回應，nginx 也沒有紀錄 |
| 17:21:51 | 開機 |
| 17:26:46–17:38 | nginx 起來了，docker 還沒：containerd 啟動逾時兩次，客戶收到約 340 次 502 |
| 17:36:11 | llama 行程啟動 |
| 17:38:19 | API 就緒；llama 還在載入，API 回 503、自身 `/health` 也是 503（容器顯示 unhealthy） |
| 17:39:16–17:44:32 | llama 載入模型約 5 分鐘 |
| 17:39:51 | docker daemon 完成初始化 |
| 17:44:27 | 最後一個 503（共 137 次：125 次 llama 回「Loading model」，12 次連不上） |
| 17:44:47 | 第一個 200 |

客戶端看到的中斷約 61 分鐘。容器沒被重建，`RestartCount` 仍是 0。重開後 llama 行程啟動到能服務約 8 分半，其中載入模型 5 分鐘；平常冷啟動要多久還沒量過。

這次事件對第 2 項的影響：

- 主機整台卡住時，主機上的 Telegraf、watchdog 都一起停，必須有一個在別台機器的外部探針（打公開的 `/health` 或推論）才看得到。
- watchdog 要有啟動寬限：llama 回 503「Loading model」或容器剛啟動的幾分鐘內不算失敗，否則冷啟動慢的時候會反覆重啟、越拖越久。
- `/health` 503 但 llama 在載入，和 llama 掛掉是兩種狀態，指標要分開記。

## 2. 與文件或交辦背景不符之處

- README 寫目前模型是 D3（`vllm-d3-flash-Q4_K_M.gguf`），實際是 `clef`。D3 的模型目錄與映像 `local/llama.cpp:d3-4413a192` 都已不在，`clef-model-switch d3` 會失敗。
- README 寫 API 只聽 loopback，實際也綁在主機私網 IP 的 `18100`。
- 運行映像對應哪個目錄：`main.py` 兩邊相同，差別在映像內那份不在 repo 的 `api_server.py` 與只在本機的基底映像。
- repo 內 `deploy/systemd/clef-flash.service.d` 對應的 `clef-flash.service` 在主機上已不存在（`systemctl list-unit-files 'clef*'` 只有 restart timer/service）。
- `clef-model-switch clef` 在已經是 clef 時只檢查健康、不會重建，不能拿來還原參數。

## 3. 還不知道的

- 每日重啟當初要解決什麼。時間點看起來是 11-19 修正前的權宜之計，但沒找到紀錄。
- API 長時間跑會不會漲記憶體：目前只有 12 小時的一個點。
- 內部 InfluxDB 有誰在看、有沒有儀表板或告警。12-04 那台主機曾關機，那段時間的遙測也就斷了。
- 直連 `18100` 的客戶：今天的計數看不到，但只看了一天，而 API 日誌本身分不出來。
- llama 內部排隊：API 的 semaphore 上限 64、llama 只有 2 個 slot，所以真正的排隊在 llama 裡，API 的「queue full」一次都沒觸發過。llama 排隊深度目前量不到。

## 4. 第 2 項計畫：監控與健康檢查

依影響範圍分四層，每層開始前把指令與回滾方式給使用者確認。

### 層 A：不碰正式服務

1. `clef-flash-watchdog`（systemd timer，root，每 60 秒）負責探測與蒐集，結果寫成一個狀態檔（Influx line protocol），Telegraf 只讀這個檔。這樣 Telegraf 不必加入 docker 群組（等於給 root），憑證也不必在磁碟上多放一份。
   - 探針：`GET 127.0.0.1:18080/health`，再用切換工具的 smoke 題目打 `POST 127.0.0.1:18100/v1/systemone`（一題、逾時 15 秒）。只看 `/health` 抓不到 GPU 權限消失這類狀況，所以一定要真的推論。
   - 蒐集：llama `/slots` 忙碌 slot 數；兩個容器的健康狀態與啟動時間；記憶體用 cgroup `memory.stat` 的 `anon`（`memory.current` 含模型 mmap 的 page cache，看不出洩漏）；每個容器的顯存（`nvidia-smi --query-compute-apps` 的 pid 對回容器），一併看到 openVman 的行程。
   - 重啟次數由 watchdog 自己累計：`docker restart` 與切換工具的重建都不會增加 `RestartCount`。
2. 動作規則，先以 `DRY_RUN=1` 與每日重啟並行數天，只記錄「本來會重啟」：
   - 連續 3 次失敗才動作；llama 健康檢查或推論失敗就先重啟 llama 再重啟 API，只有 API 失敗就只重啟 API。
   - 啟動寬限 15 分鐘：llama 回 503「Loading model」、或任一容器啟動未滿 15 分鐘時只記錄不動作（12-10 重開後光載入就花了 5 分鐘）。
   - 冷卻 15 分鐘；24 小時內超過 3 次就停手、只記 CRIT，不再無限重啟。
   - 每次結果寫 journal 與狀態檔。
   - 探針請求會算進 `clef_inference`，每分鐘一筆，相對每天 5 萬多筆可忽略。層 D 讓 API 認得探針標頭後再分開。
3. dry-run 跑幾天沒有誤判，再停掉 `clef-flash-restart.timer`（停用，不刪，保留檔案作回滾）。

4. 外部探針：在另一台機器每分鐘打一次公開的 `https://clef.create360.ai/health`，連續失敗就通知。主機整台卡住時，上面兩項都會跟著停。放哪台、通知誰要使用者決定。

需要 sudo：放腳本到 `/usr/local/bin`、Telegraf 設定、systemd unit，並重啟 telegraf（主機監控會斷幾秒，clef 本身不受影響）。

### 層 B：nginx reload

- clef vhost 改用有 `rt=$request_time urt=$upstream_response_time` 的 log 格式（可沿用主機上已定義的 `openvman_timed`），用 nginx 的視角記請求數、延遲與 4xx/5xx，包含 API 沒記到的 500 與掃描。
- 回滾：還原設定檔、`nginx -t && systemctl reload nginx`。

### 層 C：重建 llama 容器

- 加 `--metrics`，取得 llama 的排隊、處理中請求、tokens/s。重建會重載模型，期間服務中斷（時間未量過）。
- 做法比照 `clef-model-switch`：停舊容器、改名留著、用新參數建立、健康與 smoke 通過才刪舊的，失敗就刪新的、把舊的改回原名啟動。
- 和第 4 項（改 compose、改用 CDI）一起做比較划算，避免重建兩次。

### 層 D：API 新版本

- `UnicodeEncodeError` 這類請求內容問題回 400，並一律記遙測。
- 加 in-flight／等待中數量、遙測失敗計數，提供 `/metrics` 或推 Influx。
- uvicorn 加 `--forwarded-allow-ips` 信任本機 nginx，日誌才看得到真實客戶 IP。
- 認得探針標頭，不把探針算進客戶流量。
- 遙測憑證改從環境變數或 secret 檔讀，移除映像內寫死的那份（與第 4 項一起）。

## 5. 後續項目：盤點時看到的

- 第 3 項（入口）：今天的流量全經 nginx，關掉私網 IP 上的 `18100` 阻力看起來不大，但要先觀察一週（層 B 的 log 加上層 D 的真實 IP）。
- 第 4 項（可重現部署）：要補進 repo 的有映像內的 `api_server.py`（去掉憑證）、`1.0.1-telemetry` 基底的建置方式、上面兩段啟動參數、`clef-model-switch`、restart 腳本與 timer；GPU 改用 CDI。GGUF 的 sha256 尚未計算（6 GB，跑一次即可）。
- 第 5 項（推論參數）：目前 2 slot × 8192 context、batch/ubatch 4096；尖峰平均 1.7 rps，llama 日誌每次 `n_tokens` 約 250–800。量基準要避開尖峰並同時看 openVman 的 GPU 用量。

## 5a. 第 5 項基準（2026-12-10，只用既有日誌，未加負載）

來源：llama 容器日誌（12-07 01:29 到 12-10 18:30，約 81 小時、197,639 個任務）的 launch／release 時間與 `n_tokens`，以及 nginx access log。

| 項目 | 數值 |
| --- | --- |
| 單次服務時間 | p50 0.156 秒、p90 0.592 秒、p99 1.619 秒 |
| 每次 input tokens | p50 327、p90 566、p99 918、最大 3,747 |
| 處理速度（tokens／服務時間，中位數） | 約 2,164 tokens/s |
| 兩個 slot 的忙碌比例 | 都閒 33%、一個忙 54.7%、兩個都忙 12.2% |
| 每秒到達數（有流量的秒） | p50 2、p90 6、p99 8、最大 21 |
| 每小時請求數 | 12-09 介於 1,521 到 5,153；12-10 尖峰 6,068 |

- 11-26 的「GPU 100%」是真實流量，不是壓測：當天約 19.4 萬次，是現在每天約 5.6 萬次的 3 倍多。
- 流量沒有固定的離峰空窗：12-09 每小時最少也有 1,500 次以上；12-10 00:37–08:31 完全沒流量，但只出現過一次。
- 每秒到達數常超過 2，所以尖峰時 llama 內部會排隊；`--parallel` 是首要測試項。
- 每個 slot 的 context 是 `ctx-size ÷ parallel`（目前 8192）。最大請求 3,747 tokens，所以 `--parallel 4` 搭配 16384 時每 slot 只剩 4096，會擋掉最大的那類請求；要同時調 ctx。

## 5b. 第 5 項實測（2026-12-10 18:48，正式 llama 直連，目前設定 b11561、parallel 2）

工具：`bench/clef_bench.py`（分支 `feat/bench`）。題目 500 個不重複，`--token-scale 0.52` 校正後實際 input tokens p50 352、p90 577，接近真實流量。測試時正式流量照常進來（約每秒 0.3 次）。

| 併發 | 請求數 | req/s | input tokens/s | p50 | p95 | p99 | 錯誤 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 158 | 5.25 | 2,017 | 0.160 秒 | 0.320 秒 | 0.525 秒 | 0 |
| 2 | 170 | 5.62 | 2,081 | 0.334 秒 | 0.542 秒 | 0.926 秒 | 0 |

- 併發從 1 到 2，吞吐只多 7%，延遲變成兩倍：GPU 在約 2,000 input tokens/s 就滿了。決策模型只做 prefill、不生成，加 `--parallel` 不太能提高吞吐，只是讓更多請求一起變慢。
- 目前容量約每秒 5.5 次（每小時約 2 萬次）。12-10 尖峰每小時 6,068 次還夠；11-26 那天平均每小時約 8 千次、瞬間每秒到達最多 21 次，瞬間會排隊。
- 同一份 50 題黃金答案錄兩次完全一致（choice 100%、機率差 0），之後換參數或換版本可直接拿來比對。
- 因此參數測試的優先順序改為：升級 llama.cpp（10 月後有 #32713「non-causal batch 放進一個 ubatch」、#33305 決策模型 API 重構、#32078 GDN 層改 fused 等），其次是 flash attention 與 batch/ubatch；`--parallel` 與 KV cache 型別放最後。
- vLLM／SGLang：clef-flash 官方只有 BF16（約 18 GB），A4000 放不下，也沒有官方 4-bit 版本；SGLang 只列 Hopper／Blackwell。不測。
- Gemma 4 E4B：生成式模型，沒有決策 head，換過去會改變 API 回傳的機率與 confidence，需要有標準答案的題目才能比較。不測。

## 5c. 第 3 項：對外加 API key（2026-12-11 12:43:39 生效）

- 主要流量來自外部、身分已確認的非公司服務，決定擋掉，改為需要 API key。
- nginx 驗證 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`，沒帶或帶錯一律 401 JSON。`/health`、`/docs`、`/redoc`、`/openapi.json`、ACME 路徑與 CORS 預檢不驗證。
- key 只放在主機上 root 專用的 `/etc/nginx/clef-secrets/`（0600），設定檔用 include 讀取。key 字串超過 64 bytes，所以另加 `conf.d/00-map-hash.conf`（`map_hash_bucket_size 128;`），它必須排在所有 map 之前。
- 公司內部呼叫端：jti-ai（正式與 rag 的 backend）已帶 key 並實測 200；openVman 的決策路由把 clef 當 Gemini 的備援，補 key 交由 openVman 處理。
- 生效後外部來源全數 401，llama 每分鐘處理量從 65–84 降到 0。
- watchdog、壓測工具、`clef-model-switch` 都走 loopback 18100／18080，不受影響。
- 還沒做：API 容器仍綁在主機私網 IP 的 18100，直連會繞過驗證；限流。
- 回滾：還原 `conf.d/clef-api.conf.bak-20261211-before-api-key`，`nginx -t && systemctl reload nginx`。

## 5d. compose 切換與 `--parallel 1`（2026-12-11 17:20 生效）

- 併發 4 以上時，偶爾有請求卡約 30 秒：第二個 slot 在兩個請求幾乎同時進來時會空等約 30 秒才處理。gb10 與 A4000 都重現，llama.cpp b11561 與 b13043 都有。正式日誌 81 小時內有 19 筆超過 25 秒。
- `--parallel 2` 不增加吞吐（prefill 已吃滿 GPU），因此改成 `--parallel 1`、`--ctx-size 8192`，每 slot context 不變。
- 切換成 compose：服務中斷約 19 秒，模型重載 8 秒（檔案在 page cache）。
- 驗證：
  - 18080／18100 只聽 127.0.0.1，GPU 走 CDI。
  - 50 題黃金答案與切換前完全一致。
  - 公開 401／200、jti-ai 實打 200、watchdog dry-run ok、遙測 0 錯誤。
  - 併發 1／2／4／8 的 p99 為 0.76／0.93／1.06／1.76 秒，最慢 1.84 秒，30 秒卡頓消失。
- nginx 改由 `deploy/nginx/render.sh --install` 安裝，增加延遲日誌 `/var/log/nginx/clef-access.log`，`X-Forwarded-For` 改為覆寫，API 日誌已記到真實來源 IP。
- `~/bin/clef-model-switch` 已停用（改名 `.retired-20261211`），換模型改用 `.env` 與 `docker compose up -d llama`。
- 舊容器保留為 `clef-flash-service-pre-compose`、`clef-flash-api-pre-compose`（已停止、不自動重啟）。

### Gemma 4 E4B 對照（POC-75，A4000，同一時段）

| 項目 | clef-flash（np 1） | Gemma 4 E4B Q4_K_M（logprob 打分） |
| --- | --- | --- |
| openVman 112 題準確率（正序／反序） | 97.3% / 97.3% | 99.1% / 96.4% |
| 正反序答案翻轉 | 0 / 112 | 5 / 112 |
| ECE（最大機率） | 0.047 | 0.008 |
| 每筆延遲 p50／p95（50 題多題 payload） | 0.163 / 0.277 秒 | 0.206 / 0.392 秒 |
| 顯存 | 約 7.4 GB | 約 3.6 GB |

樣本只有 112 題，差距在一兩題之內；Gemma 對選項順序較敏感，多題請求較慢。目前沒有換模型的依據。

## 5e. 後端換成 Gemma 4 E4B（2026-12-14 10:23 生效）

- 決策：使用者為了省顯存（llama 7.46 GB → 4.70 GB）並保留音訊輸入能力，決定改用 Gemma 4 E4B（unsloth Q4_K_M + mmproj F16）。自傷判斷的退步經評估後接受：jti-ai 以 Jev 優先，這裡只是第一層過濾，後面還有大模型。
- 作法：facade 新增 `CLEF_BACKEND=generative`，把 `/v1/systemone` 每題轉成一次 chat completion，取第一個 token 的 logprob 換算各選項機率；回應格式與 clef 相同，客戶端不用改。compose 以 `compose.gemma.yaml` override 切換，API 映像 `local/clef-flash-api:2.1.2`。
- 上線前零脈絡審查修正：
  - 模型輸出對不上選項時回 502，不再默默回 0.5。
  - 選項改用字母 A–T，score 改用數字，避免選項名稱有共同開頭時答案顛倒。
  - 上游扇出加上限：單一請求 4、全程序 8；題數上限 32、選項上限 20。
  - STATE 一律編成單行 JSON，使用者文字偽造不出段落。
  - watchdog 加上 `auto` 探測，會自動改用 chat。
- 提示改回一般的 `STATE:`／`QUESTION:`／`OPTIONS:` 標題：`<<<` 分隔符號會被 Gemma 當成答案的第一個 token。
- A4000 驗證（2.1.2，切換前在旁邊的埠跑）：

| 項目 | clef（np 1） | Gemma 4 E4B |
| --- | --- | --- |
| 112 題路由分類（正序／反序） | 109 / 109 | 108 / 110 |
| 正反序答案翻轉 | 0 | 4 |
| 自傷 81 題召回／誤報（門檻 0.5） | 34/37、3/44 | 30/37、1/44 |
| 自傷題延遲 p50／最慢 | 0.12 / 0.13 秒 | 0.155 / 0.189 秒 |
| 併發 1／4／8 最慢 | 1.47 / 1.10 / 1.76 秒 | 0.71 / 6.12 / 4.45 秒 |
| 吞吐 | 約 5.8 req/s | 約 4.0–4.3 req/s |
| 圖片紅／藍 | 正確 | 正確 |

- Gemma 在自傷題漏的主要是「已在準備方法、工具」類（6 題中 1 題），且提示詞注入會被騙（雙向各 1 題）。
- 切換：服務中斷約 46 秒。驗證項目：
  - 公開網址 401／200。
  - jti-ai 正式與 rag 實打 200，約 0.4 秒。
  - watchdog dry-run 自動改用 chat 探測。
  - 遙測 0 錯誤。
- 回滾：`cp ~/.config/clef-flash/env.clef-backup-20261214 .env && docker compose up -d`，clef 模型檔與映像保留。
- 待觀察：
  - facade 的 p99（c=4 有一筆 6.1 秒，jti-ai 限 0.8 秒）。
  - choice 正反序取平均（`CLEF_GENERATIVE_ORDER_AVERAGE=1`）能減少翻轉，代價是 choice 與 score 多一次呼叫。

## 6. 回滾一覽

compose 化之後的部署與回滾以 `docs/DEPLOY.md` 為準；下表是各項變更的回滾方式。

| 動作 | 回滾 |
| --- | --- |
| Telegraf 讀狀態檔 | 刪 `/etc/telegraf/telegraf.d/clef.conf`，`systemctl restart telegraf` |
| watchdog timer | `systemctl disable --now clef-flash-watchdog.timer` |
| 停每日重啟 | `systemctl enable --now clef-flash-restart.timer` |
| nginx vhost | 還原 `conf.d/clef-api.conf.bak-<時間>`，`nginx -t && systemctl reload nginx` |
| API key | 同上，還原加 key 之前的備份 `clef-api.conf.bak-20261211-before-api-key` |
| compose 化 | `docker compose down`，把改名保留的 `*-pre-compose` 兩個容器改回原名並啟動 |
| API 版本 | `.env` 的 `CLEF_API_TAG` 改回前一版，`docker compose up -d api` |
| 後端換回 clef | `cp ~/.config/clef-flash/env.clef-backup-20261214 .env && docker compose up -d` |
