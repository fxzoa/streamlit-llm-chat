# Simple LLM Chat (Streamlit)

OpenAI 互換 API に接続し、複数のモデルプロバイダーを登録・切り替えできる Streamlit 製チャット Web UI です。

## 機能
- **複数プロバイダーの登録・切り替え**: サイドバーのセレクトボックスから登録済みのプロバイダー（OpenAI, Ollama, LM Studio, OpenRouter, Groq, Google Gemini OpenAI互換, カスタム等）を即座に切り替え可能
- **プリセット付き追加 & CRUD 管理**: テンプレートから新規プロバイダーを追加し、プロバイダー名・Base URL・API キー・モデル名・システムプロンプトを編集・保存・削除可能
- **設定の永続化**: プロバイダー一覧および選択中のプロバイダーは `providers.json` に保存（初回起動時は `.env` または環境変数から初期プロバイダーを自動生成）
- **ストリーミング応答**: `st.write_stream` によるリアルタイムな回答表示
- **会話履歴管理**: セッション内の履歴表示とワンクリッククリア

## ファイル構成
- `app.py`: Streamlit UI およびチャット画面エントリポイント
- `provider_store.py`: 複数プロバイダー設定の読み書き・CRUD・プリセット定義
- `llm_client.py`: OpenAI 互換 API クライアントおよびペイロード構築
- `.env` / `.env.example`: 初回起動時のデフォルトプロバイダー設定
- `providers.json`: 画面から保存されたプロバイダー一覧（`.gitignore` 対象）

## セットアップと起動

```bash
cd /mnt/d/streamlit-llm-chat
uv venv .venv
uv pip install -r requirements.txt
```

必要に応じて `.env.example` を `.env` にコピーして初期プロバイダー値を設定してください（起動後は画面上の「プロバイダーを追加」「設定を保存」から管理できます）。

```bash
.venv/bin/streamlit run app.py
```

ブラウザで `http://localhost:8501` を開くと利用できます。
