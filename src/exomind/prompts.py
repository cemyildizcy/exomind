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
        if lang == "tr":
            title = f"ExoMind Kurulum İstemi — {label}"
            prompt = (
                f"{label} için ExoMind yerel bellek sistemini kur ve doğrula:\n\n"
                "1. Python sürümünün `>= 3.11` olduğunu doğrula (`python --version`).\n"
                f"2. ExoMind paketini kur veya güncelle (`uv tool install exomind` veya `pip install -U exomind`).{codex_net_tr}\n"
                "3. **Kurulum sihirbazını çalıştır — varsayılanlarla sessizce ATLAMA!**\n"
                "   Etkileşimli terminal varsa `exomind init --import-existing` çalıştır; ajan sohbeti içindeysen aşağıdaki 7 adımlık kurulum sihirbazını kullanıcıya tek tek sorup yanıtlarını al:\n"
                "   - **Dil:** `tr` veya `en`\n"
                "   - **Adın ve kısa bağlamın:** (örn. bölüm, iş, odak)\n"
                "   - **Kurulum klasörü:** Mevcut klasörde mi kurulsun, yoksa yeni bir kişisel ikinci beyin klasörü mü açılsın? "
                "Yeni klasör seçilirse kullanıcının adına göre `<AdSoyad>OS` formatında öner (örn. `CemYildizOS` gibi, Türkçe karakterler ASCII + PascalCase + `OS`), tam yolu onaylatıp klasörü oluştur.\n"
                "   - **Ajan adı, rolü ve tonu:** (varsayılan: `ExoMind` / `Bilişsel Düşünme Ortağı` / `doğrudan, yüksek sinyal, öz`)\n"
                "   - **Proje / çalışma alanı adı ve ana hedefler:** (`;` ile ayrılmış)\n"
                "   - **Başlangıç değişmez kuralları:** (`omega=5.0`, varsa)\n"
                "   - **Obsidian Vault modu:** Açılsın mı? (isteğe bağlı, zorunlu değil)\n"
                "   Kullanıcının yanıtlarını aldıktan sonra gerçek değerlerle başlat:\n"
                f"   `exomind init --dir \"<hedef_klasor>\" --lang tr --user \"<ad>\" --context \"<baglam>\" --agent \"<ajan>\" --role \"<rol>\" --tone \"<ton>\" --project \"<proje>\" --goal \"<hedefler>\" --rules \"<kurallar>\" --import-existing --non-interactive{proj_flag}` (Obsidian istendiyse `--obsidian` ekle).\n"
                f"4. Seçilen `<hedef_klasor>` içinde {label} yaşam döngüsü hook'larını ve 12 araçlı yerel MCP sunucusunu bağla:\n"
                f"   `exomind hooks install --agent {target} --mcp --dir \"<hedef_klasor>\"{proj_flag}`\n"
                "5. Sağlık, salt-okunur doğruluk denetimi ve açılış bağlamını test et:\n"
                f"   `exomind doctor --dir \"<hedef_klasor>\"{proj_flag}`\n"
                f"   `exomind audit --dir \"<hedef_klasor>\"{proj_flag}`\n"
                f"   `exomind hook session-start --dir \"<hedef_klasor>\"{proj_flag}`\n"
                "6. **İlk açılış özetini kullanıcıya net biçimde göster:**\n"
                f"   - Bundan sonra {label} içinde **hangi ana klasörü açması gerektiğini** (`<hedef_klasor>`)\n"
                "   - ExoMind bellek dosyalarının **tam olarak nerede tutulduğunu** (`<hedef_klasor>/.exomind/<proje>/`)\n"
                "   - Obsidian açıldıysa Obsidian'da hangi klasörü vault olarak açacağını\n"
                "   - Kalıcı kurallar için `exomind remember --rule \"...\"` ve oturum sonu için `exomind hook session-end` kullanımını."
            )
        else:
            title = f"ExoMind Setup Prompt — {label}"
            prompt = (
                f"Set up and verify ExoMind local-first memory for {label}:\n\n"
                "1. Verify Python `>= 3.11` (`python --version`).\n"
                f"2. Install or upgrade ExoMind (`uv tool install exomind` or `pip install -U exomind`).{codex_net_en}\n"
                "3. **Run the setup wizard — do NOT silently skip it with defaults!**\n"
                "   If an interactive TTY is available, run `exomind init --import-existing`; inside an agent chat, ask the user through the 7-step setup wizard first:\n"
                "   - **Language:** `en` or `tr`\n"
                "   - **Your name & short context:** (e.g. role, study/work focus)\n"
                "   - **Workspace folder:** Initialize in the current folder, or create a dedicated personal second-brain folder? "
                "If creating a new folder, suggest `<NameSurname>OS` in ASCII PascalCase based on the user's name (e.g. `CemYildizOS`, `AliceSmithOS`), confirm the full path, and create it.\n"
                "   - **Agent name, role & tone:** (default: `ExoMind` / `Cognitive Thinking Partner` / `direct, concise, high-signal`)\n"
                "   - **Project / workspace name & primary goals:** (`;`-separated)\n"
                "   - **Initial invariant rules:** (`omega=5.0`, optional)\n"
                "   - **Obsidian Vault mode:** Enable or skip? (optional, not required)\n"
                "   Once the user answers, initialize with their real values:\n"
                f"   `exomind init --dir \"<target_folder>\" --lang en --user \"<name>\" --context \"<context>\" --agent \"<agent>\" --role \"<role>\" --tone \"<tone>\" --project \"<project>\" --goal \"<goals>\" --rules \"<rules>\" --import-existing --non-interactive{proj_flag}` (add `--obsidian` if requested).\n"
                f"4. Inside `<target_folder>`, wire {label} lifecycle hooks and the 12-tool native MCP server:\n"
                f"   `exomind hooks install --agent {target} --mcp --dir \"<target_folder>\"{proj_flag}`\n"
                "5. Verify diagnostics, read-only audit, and opening context injection:\n"
                f"   `exomind doctor --dir \"<target_folder>\"{proj_flag}`\n"
                f"   `exomind audit --dir \"<target_folder>\"{proj_flag}`\n"
                f"   `exomind hook session-start --dir \"<target_folder>\"{proj_flag}`\n"
                "6. **Report a clear first-launch summary to the user:**\n"
                f"   - Exactly **which folder to open** in {label} from now on (`<target_folder>`)\n"
                "   - Exactly **where ExoMind stores memory files** (`<target_folder>/.exomind/<project>/`)\n"
                "   - If Obsidian was enabled, which folder to open as a vault\n"
                "   - How to pin permanent rules (`exomind remember --rule \"...\"`) and save handoffs (`exomind hook session-end`)."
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
