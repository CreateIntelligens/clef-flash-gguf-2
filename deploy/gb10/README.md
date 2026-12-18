# gb10 部署

在本目錄執行 `docker compose` 指令。`.env`（Tunnel token）與 `secrets/`（API 金鑰）不進版控；repo 根目錄的 `.env`、`secrets` 是指向這裡的連結，保留舊路徑。

## 用途

一個 Gemma 4 E4B，對外兩種端點：一般聊天與決策。網址 `llm.create360.ai`（Cloudflare Tunnel），內網 `http://10.9.0.37:8890`。

| 端點 | 用途 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 格式聊天，支援 `"stream": true` |
| `POST /v1/decision` | 決策，請求與回應格式同 clef 的 `/v1/systemone`（舊路徑也保留） |
| `GET /v1/models` | 模型清單 |
| `GET /health` | 健康檢查，不需金鑰 |

金鑰：`Authorization: Bearer <key>` 或 `X-API-Key: <key>`。每個呼叫端一把，放在 `secrets/keys.env`（不進版控）；nginx 讀 `secrets/bearer.map`、`secrets/header.map`。換金鑰後 `docker compose restart nginx`。

## 組成
- 模型：`~/ollama-gemma4-e4b-api` 的 `gemma4-e4b-llm`（llama.cpp b11561，np 4），音檔審核也共用它。
- `decision`：facade，程式在本 repo 的 `clef-flash-api/`（generative 模式，讀第一個 token 的機率）。
- `nginx`：驗金鑰、限速、分流；llama.cpp 其他管理端點不對外。
- `cloudflared`（profile `tunnel`）：`.env` 放 `CF_TUNNEL_TOKEN` 後 `docker compose --profile tunnel up -d`。

## 實測（2026-12-18）
外網（gb10 經 Cloudflare 繞回）：/v1/decision 0.64～0.96 秒、/v1/chat/completions 短回答 0.76 秒，串流正常。

gb10 本機：
決策延遲：空閒 p50 145 ms／p95 258 ms；同時 1 條長聊天 191／467 ms；3 條長聊天 268／446 ms，最慢 681 ms。

## 音檔
不另開端點：`/v1/chat/completions` 的訊息內容放 `{"type":"input_audio","input_audio":{"data":<base64>,"format":"wav"}}` 即可（模型有載 mmproj）。
音檔審核服務（`~/ollama-gemma4-e4b-api`）的 8054 已不對外，只剩同機 worker 走 compose 內部網路使用。

## 注意
- 模型只有 4 個槽，聊天、決策、音檔審核一起滿載時會排隊。
- 回應裡的 `model` 回報實際載入的模型（`gemma-4-e4b`）；請求的 `model` 欄位填什麼都會被忽略。
- Cloudflare 會擋 Python 內建 urllib 的預設 User-Agent（回 403）；httpx、requests、node、axios、curl 都正常。用 urllib 時請自訂 User-Agent。
