# Simple LLM Chat (Streamlit)

OpenAI 互換 API に接続できるシンプルな Streamlit 製チャット Web UI です。

## 機能
- **画面からの接続設定**: サイドバーから接続先 LLM の Base URL、API キー、モデル名、システムプロンプトを動的に変更可能
- **デフォルト LLM 設定**: `.env`（または環境変数）からの初期値読み込み、および画面上の「デフォルト保存」ボタンによる `.env` への設定保存に対応
- **ストリーミング応答**: `st.write_stream` によるリアルタイムな回答表示
- **会話履歴管理**: セッション内の履歴表示とワンクリッククリア

## セットアップと起動

```bash
cd /mnt/d/streamlit-llm-chat
uv venv .venv
uv pip install -r requirements.txt
```

必要に応じて `.env.example` を `.env` にコピーしてデフォルト値を設定してください（画面上の「デフォルト保存」ボタンからも作成・更新できます）。

```bash
.venv/bin/streamlit run app.py
```

ブラウザで `http://localhost:8501` を開くと利用できます。
