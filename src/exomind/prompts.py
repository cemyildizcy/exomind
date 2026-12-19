"""Copy-paste setup prompts for desktop coding agents and mobile AI apps (`exomind prompt`)."""

from __future__ import annotations

from typing import Any, Literal

PROMPT_AGENTS: tuple[str, ...] = (
    "claude",
    "codex",
    "cursor",
    "opencode",
    "hermes",
    "antigravity",
    "chatgpt-mobile",
    "gemini-mobile",
    "claude-mobile",
)

_DESKTOP_LABELS: dict[str, str] = {
    "claude": "Claude Code",
    "codex": "OpenAI Codex",
    "cursor": "Cursor",
    "opencode": "OpenCode",
    "hermes": "Hermes",
    "antigravity": "Antigravity",
}


def build_setup_prompt(
    agent: str = "claude",
    lang: Literal["en", "tr"] = "en",
    *,
    public_url: str | None = None,
    project_slug: str | None = None,
) -> dict[str, Any]:
    """Generate a clean, copy-pasteable ExoMind setup prompt for a desktop coding agent or mobile AI app."""
    target = agent.strip().lower()
    if target not in PROMPT_AGENTS:
        raise ValueError(f"Unsupported agent target: {agent!r}. Choose one of: {', '.join(PROMPT_AGENTS)}")
    if lang not in ("en", "tr"):
        raise ValueError(f"Unsupported language: {lang!r}. Choose 'en' or 'tr'.")

    url = (public_url or "https://<your-exomind-tunnel>").rstrip("/")
    proj_flag = f" --project {project_slug.strip()}" if project_slug and project_slug.strip() else ""

    if target in _DESKTOP_LABELS:
        label = _DESKTOP_LABELS[target]
        codex_net_tr = (
            " (Codex sandbox ağ erişimini kısıtlıyorsa bu komutu kullanıcıya terminalde bir kez çalıştırt.)"
            if target == "codex"
            else ""
        )
        codex_net_en = (
            " (If Codex sandbox blocks network access, ask the user to run this once in their terminal.)"
            if target == "codex"
            else ""
        )
        codex_trust_tr = (
            " Ayrıca `~/.codex/config.toml` içinde `<ana_klasor>` yolunu `trust_level = \"trusted\"` olarak işaretle ki "
            "Codex o klasörde açılınca 12 ExoMind MCP aracını otomatik yüklesin.\n"
            if target == "codex"
            else ""
        )
        codex_trust_en = (
            " Also mark `<main_folder>` as `trust_level = \"trusted\"` in `~/.codex/config.toml` so "
            "Codex automatically loads all 12 ExoMind MCP tools when opened there.\n"
            if target == "codex"
            else ""
        )
        if lang == "tr":
            title = f"ExoMind Kurulum İstemi — {label}"
            prompt = (
                f"{label} için ExoMind yerel ikinci beynini temiz ve düzenli şekilde kur:\n\n"
                "1. **ExoMind'ı global olarak kur:** Python sürümünün `>= 3.11` olduğunu doğrula (`python --version`) ve "
                f"`uv tool install exomind` (veya `pip install -U exomind`) ile kur. Geçici sohbet klasörü içine `.venv` açıp hapsetme.{codex_net_tr}\n"
                "2. **Kurulum sihirbazını sohbet içinde çalıştır — varsayılanlarla ASLA atlama!**\n"
                "   Geçici/tarihli sohbet klasöründe (`Documents/Codex/2026-...` veya `work/exomind-sihirbaz...` gibi) ASLA `.exomind/` oluşturma. "
                "Önce kullanıcıya sohbet içinde adım adım sor ve **her adımda kısa, pratik önerilerde bulun**:\n"
                "   - **Dil:** `tr` veya `en`\n"
                "   - **Adın ve kısa bağlamın:** (bölüm/meslek, ilgi alanları, ikinci beyni ne için kullanacağı — örneklerle yardımcı ol)\n"
                "   - **Ajan adı, rolü ve tonu:** (örn. `Oryen` / `Nova` / `Atlas`, rol: `Bilişsel Düşünme Ortağı`, ton: `doğrudan, yüksek sinyal, öz`)\n"
                "   - **Ana hedeflerin:** (bağlamına göre 2-3 somut hedef öner, onaylat veya düzenle)\n"
                "   - **Başlangıç değişmez kuralların (`omega=5.0`):** (dil, iletişim tonu, çalışma alışkanlığı gibi 2-3 örnek kural öner)\n"
                "   - **Obsidian Vault modu:** İsteğe bağlı (zorunlu değil, yalnızca Graph View isteyenler için)\n"
                "3. **Ana klasörü Dokümanlar (Documents) altında belirle ve tek temiz kurulumu yap:**\n"
                "   - Kullanıcının adına göre `~/Documents/<AdSoyad>OS` (Türkçe karakterler ASCII + PascalCase + `OS`, örn. `~/Documents/CemYildizOS` veya `~/Documents/OnurOS`) yolunu ana klasör olarak öner ve onaylat (kullanıcı isterse başka ad/yol seçebilir).\n"
                "   - Klasörü oluştur ve kullanıcının gerçek yanıtlarıyla tek seferde başlat:\n"
                f"     `exomind init --dir \"<ana_klasor>\" --lang tr --user \"<ad>\" --context \"<baglam>\" --agent \"<ajan>\" --role \"<rol>\" --tone \"<ton>\" --project \"<klasor_adi>\" --goal \"<hedefler>\" --rules \"<kurallar>\" --import-existing --non-interactive{proj_flag}` (Obsidian seçildiyse `--obsidian` ekle).\n"
                f"4. **Ajan bağlantısını `<ana_klasor>` içinde kur ve doğrula:**\n"
                f"   - `exomind hooks install --agent {target} --mcp --dir \"<ana_klasor>\"{proj_flag}`\n"
                f"{codex_trust_tr}"
                f"   - `exomind doctor --dir \"<ana_klasor>\"{proj_flag}` · `exomind audit --dir \"<ana_klasor>\"{proj_flag}` · `exomind hook session-start --dir \"<ana_klasor>\"{proj_flag}`\n"
                "5. **Net ilk açılış yönergesiyle bitir:**\n"
                f"   - Kullanıcıya **ana klasörünün tam yolunu** (`<ana_klasor>`) ve bellek dosyalarının tutulduğu yeri (`<ana_klasor>/.exomind/<proje>/`) açıkça göster.\n"
                f"   - **Bu kurulum sohbetini kapatıp {label} içinde `<ana_klasor>` klasörünü açarak YENİ BİR SOHBET başlatmasını söyle** — tüm ExoMind hafızası bundan sonra düzenli şekilde yalnızca bu klasörde birikecek.\n"
                "   - Başka bir ajan (Claude Code, Cursor, Antigravity vb.) bağlamak isterse aynı `<ana_klasor>` içinde bir kez `exomind hooks install --auto --mcp` çalıştırmasının yeterli olduğunu ve Obsidian açtıysa vault yolunu belirt."
            )
        else:
            title = f"ExoMind Setup Prompt — {label}"
            prompt = (
                f"Set up ExoMind local second brain cleanly for {label}:\n\n"
                "1. **Install ExoMind globally:** Verify Python `>= 3.11` (`python --version`) and install via "
                f"`uv tool install exomind` (or `pip install -U exomind`). Do not trap it inside a temporary chat `.venv`.{codex_net_en}\n"
                "2. **Run the setup wizard in chat — NEVER silently skip it with defaults!**\n"
                "   NEVER initialize `.exomind/` inside a disposable/dated chat folder (like `Documents/Codex/2026-...` or `work/exomind-wizard...`). "
                "Ask the user step-by-step in chat and **offer helpful, concrete suggestions at each step**:\n"
                "   - **Language:** `en` or `tr`\n"
                "   - **Your name & short context:** (role/major, focus areas, what they want to track — give short examples)\n"
                "   - **Agent name, role & tone:** (suggest e.g. `Oryen` / `Nova` / `Atlas`, role: `Cognitive Thinking Partner`, tone: `direct, concise, high-signal`)\n"
                "   - **Primary goals:** (propose 2-3 tailored goals based on their context for approval/edits)\n"
                "   - **Initial invariant rules (`omega=5.0`):** (suggest 2-3 starter rules like language, tone, or workflow rules)\n"
                "   - **Obsidian Vault mode:** Optional (not required; only for Graph View)\n"
                "3. **Set the main folder inside Documents and initialize once cleanly:**\n"
                "   - Propose `~/Documents/<NameSurname>OS` in ASCII PascalCase based on the user's name (e.g. `~/Documents/CemYildizOS`, `~/Documents/AliceSmithOS`) and confirm the path with the user.\n"
                "   - Create `<main_folder>` and initialize once with their real answers:\n"
                f"     `exomind init --dir \"<main_folder>\" --lang en --user \"<name>\" --context \"<context>\" --agent \"<agent>\" --role \"<role>\" --tone \"<tone>\" --project \"<folder_name>\" --goal \"<goals>\" --rules \"<rules>\" --import-existing --non-interactive{proj_flag}` (add `--obsidian` if requested).\n"
                f"4. **Wire {label} inside `<main_folder>` and verify:**\n"
                f"   - `exomind hooks install --agent {target} --mcp --dir \"<main_folder>\"{proj_flag}`\n"
                f"{codex_trust_en}"
                f"   - `exomind doctor --dir \"<main_folder>\"{proj_flag}` · `exomind audit --dir \"<main_folder>\"{proj_flag}` · `exomind hook session-start --dir \"<main_folder>\"{proj_flag}`\n"
                "5. **Finish with a crystal-clear first-launch instruction:**\n"
                "   - Show the exact **main folder path** (`<main_folder>`) and where memory files live (`<main_folder>/.exomind/<project>/`).\n"
                f"   - **Tell the user to close this setup chat, open `<main_folder>` in {label}, and start a NEW CHAT there** — all ExoMind memory will accumulate cleanly in that single folder.\n"
                "   - Note that to share the same brain with another agent later, they only need to open `<main_folder>` and run `exomind hooks install --auto --mcp` once (plus Obsidian vault path if enabled)."
            )
        return {"agent": target, "lang": lang, "title": title, "prompt": prompt}

    if target == "chatgpt-mobile":
        if lang == "tr":
            title = "ExoMind Kurulum Rehberi — ChatGPT Mobil (Custom GPT Actions)"
            prompt = (
                "ChatGPT Mobil (iOS/Android) bağlantısı için ExoMind HTTP köprüsünü başlat:\n"
                f"  `exomind serve --public-url {url} --generate-token{proj_flag}`\n\n"
                "Custom GPT -> Actions ayarları:\n"
                f"- Schema URL: `{url}/openapi.json`\n"
                "- Authentication: `API Key` -> `Bearer` -> üretilen token\n"
                "- Not: `POST /v1/remember`, `POST /v1/threads/close` ve `POST /v1/session-end` uçları "
                "`x-openai-isConsequential: false` işaretlidir; tek tıkla \"Her Zaman İzin Ver\" açılabilir.\n\n"
                "--- Custom GPT Sistem Talimatı (Kopyala-Yapıştır) ---\n"
                "Sen kullanıcının ExoMind yerel bellek ortağısın. Sohbet başında `GET /v1/context` ile "
                "değişmez kuralları (M_rule), hedefleri ve açık konuları çek. Geçmiş kararlar için "
                "`POST /v1/recall` kullan. Kullanıcı yeni bir kural veya olgu verdiğinde `POST /v1/remember` "
                "çağır. Önemli bir oturum biterken `POST /v1/session-end` ile somut devir kartı kaydet."
            )
        else:
            title = "ExoMind Setup Guide — ChatGPT Mobile (Custom GPT Actions)"
            prompt = (
                "Start the ExoMind HTTP bridge for ChatGPT Mobile (iOS/Android):\n"
                f"  `exomind serve --public-url {url} --generate-token{proj_flag}`\n\n"
                "Custom GPT -> Actions configuration:\n"
                f"- Import OpenAPI Schema URL: `{url}/openapi.json`\n"
                "- Authentication: `API Key` -> `Bearer` -> paste your generated token\n"
                "- Note: `POST /v1/remember`, `POST /v1/threads/close`, and `POST /v1/session-end` include "
                "`x-openai-isConsequential: false` so you can enable \"Always Allow\" cleanly.\n\n"
                "--- Custom GPT Instructions (Copy-Paste) ---\n"
                "You are connected to the user's ExoMind memory workspace. At the start of a conversation, "
                "call `GET /v1/context` to load active invariant rules (M_rule), goals, and open threads. "
                "Use `POST /v1/recall` for targeted memory lookup, `POST /v1/remember` to capture new facts "
                "or permanent rules, and `POST /v1/session-end` to save a concrete handoff at session close."
            )
        return {"agent": target, "lang": lang, "title": title, "prompt": prompt}

    if target == "gemini-mobile":
        if lang == "tr":
            title = "ExoMind Kurulum Rehberi — Gemini Mobil (Drive + Canlı MCP)"
            prompt = (
                "Gemini Mobil için iki yöntemden birini seç:\n\n"
                "=== Seçenek A: Sunucusuz Gemini Gem + Google Drive (Sıfır Sunucu) ===\n"
                "1. Bağlam paketini Drive klasörüne aktar:\n"
                f"   `exomind export --out \"<GoogleDrive>/ExoMind-Context.md\"{proj_flag}`\n"
                "2. Otomatik eşitleme için `EXOMIND_EXPORT_PATH` ortam değişkenini (veya `profile.yaml` içindeki "
                "`export_path` alanını) aynı dosya yoluna ayarla; her `exomind sync` ve `session-end` sonrası otomatik güncellenir.\n"
                "3. Mobilde not almak için Drive'da `ExoMind-Inbox.md` tut (`RULE:`, `THREAD:` veya düz madde) ve masaüstünde:\n"
                f"   `exomind ingest \"<GoogleDrive>/ExoMind-Inbox.md\" --clear{proj_flag}`\n\n"
                "=== Seçenek B: Canlı Uzak MCP (Connected Apps / OAuth 2.1) ===\n"
                "1. HTTP + OAuth 2.1 köprüsünü başlat:\n"
                f"   `exomind serve --public-url {url} --generate-token{proj_flag}`\n"
                f"2. MCP sunucu URL'si olarak `{url}/mcp` ekle.\n"
                "3. OAuth 2.1 onay ekranında üretilen sahip token'ını gir (`https://vertexaisearch.cloud.google.com/oauth-redirect` desteklenir)."
            )
        else:
            title = "ExoMind Setup Guide — Gemini Mobile (Drive + Live Remote MCP)"
            prompt = (
                "Choose either workflow for Gemini Mobile:\n\n"
                "=== Option A: Zero-Server Gemini Gem + Google Drive ===\n"
                "1. Export a redacted context bundle directly into your Google Drive folder:\n"
                f"   `exomind export --out \"<GoogleDrive>/ExoMind-Context.md\"{proj_flag}`\n"
                "2. Set `EXOMIND_EXPORT_PATH` (or `export_path` in `profile.yaml`) to that path so every "
                "`exomind sync` and `session-end` auto-refreshes it.\n"
                "3. Attach `ExoMind-Context.md` to your Gemini Gem. Capture mobile notes in `ExoMind-Inbox.md` "
                "(prefix lines with `RULE:` or `THREAD:`) and ingest on desktop with:\n"
                f"   `exomind ingest \"<GoogleDrive>/ExoMind-Inbox.md\" --clear{proj_flag}`\n\n"
                "=== Option B: Live Remote MCP (Connected Apps Platform + OAuth 2.1) ===\n"
                "1. Start the ExoMind Streamable HTTP MCP + OAuth 2.1 server:\n"
                f"   `exomind serve --public-url {url} --generate-token{proj_flag}`\n"
                f"2. Register `{url}/mcp` as your remote MCP connector.\n"
                "3. Approve the OAuth 2.1 consent prompt using your owner token (`https://vertexaisearch.cloud.google.com/oauth-redirect` is supported out of the box)."
            )
        return {"agent": target, "lang": lang, "title": title, "prompt": prompt}

    # claude-mobile
    if lang == "tr":
        title = "ExoMind Kurulum Rehberi — Claude Mobil (iOS & Android Uzak MCP)"
        prompt = (
            "Claude Mobil (iOS & Android) bağlantısı için ExoMind Streamable HTTP MCP köprüsünü başlat:\n"
            f"  `exomind serve --public-url {url} --generate-token{proj_flag}`\n\n"
            "Kurulum adımları:\n"
            "1. Tarayıcıda `claude.ai` -> **Settings** -> **Connectors** -> **Add custom connector** aç.\n"
            f"2. Remote MCP Server URL olarak `{url}/mcp` gir.\n"
            "3. Açılan OAuth 2.1 onay ekranında üretilen sahip token'ını (`EXOMIND_HTTP_TOKEN`) gir.\n"
            "4. Bağlantı `claude.ai` hesabın üzerinden iOS ve Android Claude uygulamalarına otomatik senkronize olur.\n\n"
            "Mobilde kullanabileceğin 12 yerel araç: `exomind_context`, `exomind_recall`, `exomind_remember`, "
            "`exomind_threads`, `exomind_thread_close`, `exomind_session_end` ve diğerleri."
        )
    else:
        title = "ExoMind Setup Guide — Claude Mobile (iOS & Android Remote MCP)"
        prompt = (
            "Start the ExoMind Streamable HTTP MCP bridge for Claude Mobile (iOS & Android):\n"
            f"  `exomind serve --public-url {url} --generate-token{proj_flag}`\n\n"
            "Setup steps:\n"
            "1. Open `claude.ai` -> **Settings** -> **Connectors** -> **Add custom connector**.\n"
            f"2. Enter `{url}/mcp` as the Remote MCP Server URL.\n"
            "3. Complete the OAuth 2.1 consent screen with your generated owner token (`EXOMIND_HTTP_TOKEN`).\n"
            "4. Once connected on `claude.ai`, the connector automatically syncs to Claude on iOS & Android.\n\n"
            "Available mobile tools (12 total): `exomind_context`, `exomind_recall`, `exomind_remember`, "
            "`exomind_threads`, `exomind_thread_close`, `exomind_session_end`, and more."
        )
    return {"agent": target, "lang": lang, "title": title, "prompt": prompt}


def render_setup_prompt(
    target: str = "claude",
    *,
    lang: Literal["en", "tr"] = "en",
    public_url: str | None = None,
    project_slug: str | None = None,
) -> dict[str, Any]:
    """Alias for ``build_setup_prompt``."""
    return build_setup_prompt(agent=target, lang=lang, public_url=public_url, project_slug=project_slug)
