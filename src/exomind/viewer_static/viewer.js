/* ExoMind Viewer — vanilla JS, no dependencies. All data is rendered via textContent (no innerHTML). */
(function () {
  "use strict";

  // ---- token bootstrap: fragment (#t=...) -> sessionStorage, then scrub the URL ----
  var TOKEN_KEY = "exomind-viewer-token";
  var frag = new URLSearchParams(location.hash.slice(1));
  var token = frag.get("t") || sessionStorage.getItem(TOKEN_KEY) || "";
  if (frag.get("t")) {
    sessionStorage.setItem(TOKEN_KEY, token);
    history.replaceState(null, "", location.pathname);
  }

  var $ = function (id) { return document.getElementById(id); };
  var state = { overview: null, cards: [], recallMode: false, retier: false, loaded: {} };

  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) return;
        if (k === "class") el.className = v;
        else if (k === "text") el.textContent = v;
        else if (k.slice(0, 2) === "on") el.addEventListener(k.slice(2), v);
        else el.setAttribute(k, v === true ? "" : v);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var c = arguments[i];
      if (c === null || c === undefined || c === false) continue;
      el.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    }
    return el;
  }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }
  function fmt(n) { return (n === null || n === undefined) ? "–" : Number(n).toLocaleString("tr-TR"); }

  function toast(msg) {
    var t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(function () { t.classList.remove("show"); }, 2600);
  }
  function banner(msg) {
    var b = $("banner");
    if (!msg) { b.hidden = true; b.textContent = ""; return; }
    b.textContent = msg;
    b.hidden = false;
  }

  function api(path, body) {
    var opts = { headers: { "X-ExoMind-Token": token }, cache: "no-store", credentials: "omit" };
    if (body) {
      opts.method = "POST";
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    return fetch(path, opts).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (data) {
        if (!r.ok) {
          var err = new Error(data.error || ("HTTP " + r.status));
          err.status = r.status;
          throw err;
        }
        return data;
      });
    });
  }
  function fail(e) {
    if (e.status === 401) banner("Viewer token missing or invalid. Reopen the URL printed by `exomind ui`.");
    else banner(e.message);
  }

  // ---- shared bits ----
  function tierTag(tier) { return h("span", { class: "tag " + tier, text: tier }); }
  function idSpan(id) { return h("span", { class: "id", title: "Card id", text: id }); }

  function cardActions(card) {
    if (!card.active) return h("div", { class: "acts" });
    var acts = h("div", { class: "acts" },
      h("button", { class: "ghost", type: "button", title: "Replace with a new version", onclick: function () { doSupersede(card); } }, "Supersede"),
      h("button", { class: "danger", type: "button", title: "Soft-archive into archive/forgotten.md", onclick: function () { doForget(card); } }, "Forget")
    );
    if (state.retier && card.tier === "rule") {
      acts.insertBefore(h("button", { class: "primary", type: "button", title: "Move this rule into semantic memory", onclick: function () { doRetier(card); } }, "Demote to semantic"), acts.firstChild);
    }
    return acts;
  }

  // ---- confirm dialog ----
  function confirmDialog(opts) {
    return new Promise(function (resolve) {
      var dlg = $("dlg");
      $("dlg-title").textContent = opts.title;
      $("dlg-body").textContent = opts.body || "";
      $("dlg-quote").textContent = opts.quote || "";
      $("dlg-quote").hidden = !opts.quote;
      var wrap = $("dlg-input-wrap"), input = $("dlg-input");
      wrap.hidden = !opts.input;
      $("dlg-input-label").textContent = opts.input || "";
      input.value = opts.inputValue || "";
      var ok = $("dlg-ok");
      ok.textContent = opts.okText || "Confirm";
      ok.className = opts.danger ? "danger" : "primary";
      function done() {
        dlg.removeEventListener("close", done);
        var accepted = dlg.returnValue === "ok";
        var val = input.value.trim();
        if (accepted && opts.input && !val) { toast("Text cannot be empty."); resolve(null); return; }
        resolve(accepted ? { value: val } : null);
      }
      dlg.addEventListener("close", done);
      dlg.returnValue = "cancel";
      dlg.showModal();
      (opts.input ? input : $("dlg-cancel")).focus();
    });
  }

  function afterMutation(msg) {
    toast(msg);
    state.loaded = {};
    loadOverview();
    loadView(current, true);
  }
  function doForget(card) {
    confirmDialog({ title: "Forget this " + card.tier + "?", body: "It is soft-archived to archive/forgotten.md (not deleted) and Rules.md is re-synced.", quote: card.text, okText: "Forget", danger: true, input: null })
      .then(function (r) {
        if (!r) return;
        api("/api/forget", { id: card.card_id, reason: "forgotten via viewer" }).then(function () { afterMutation("Forgotten " + card.card_id); }, fail);
      });
  }
  function doSupersede(card) {
    confirmDialog({ title: "Supersede " + card.tier, body: "The current text is deactivated and replaced by the new text (same tier).", quote: card.text, input: "Replacement text", inputValue: card.text, okText: "Supersede" })
      .then(function (r) {
        if (!r) return;
        api("/api/supersede", { id: card.card_id, text: r.value }).then(function (res) { afterMutation("Superseded → " + (res.new_card_id || "")); }, fail);
      });
  }
  function doRetier(card) {
    confirmDialog({ title: "Demote rule to semantic memory?", body: "It leaves the pinned rule lane and becomes a recallable semantic card.", quote: card.text, okText: "Demote" })
      .then(function (r) {
        if (!r) return;
        api("/api/retier", { id: card.card_id, tier: "semantic" }).then(function () { afterMutation("Demoted " + card.card_id); }, fail);
      });
  }

  // ---- views ----
  function stat(k, v, warn) { return h("div", { class: "stat" + (warn ? " warn" : "") }, h("div", { class: "v", text: v }), h("div", { class: "k", text: k })); }

  function loadOverview() {
    return api("/api/overview").then(function (d) {
      banner(null);
      state.overview = d;
      state.retier = !!d.retier_available;
      document.documentElement.lang = d.language || "tr";
      $("hdr-meta").textContent = (d.project_name || d.project_slug) + " · v" + d.version;
      var tc = d.tier_counts || {};
      var over = d.rules_cap && d.rules_md_tokens > d.rules_cap;
      clear($("ov-stats")).append(
        stat("active cards", fmt(d.total_cards)),
        stat("rules", fmt(tc.rule)),
        stat("semantic", fmt(tc.semantic)),
        stat("episodic", fmt(tc.episodic)),
        stat("inactive", fmt(d.inactive_cards)),
        stat("open threads", fmt(d.open_threads)),
        stat(d.rules_cap ? "Rules.md tokens / " + d.rules_cap : "Rules.md tokens", fmt(d.rules_md_tokens), over),
        stat("Last-Session cards", fmt(d.hygiene && d.hygiene.last_session_cards), d.hygiene && d.hygiene.compact_recommended)
      );
      var ul = clear($("ov-warnings"));
      if (!d.warnings.length) ul.append(h("li", { class: "ok", text: "No hygiene warnings." }));
      d.warnings.forEach(function (w) { ul.append(h("li", { text: w })); });
      var kv = clear($("ov-kv"));
      [["Project", d.project_name + " (" + d.project_slug + ")"], ["User / agent", (d.user_name || "–") + " / " + (d.agent_name || "–")],
       ["Language", d.language], ["Goals", fmt(d.goals_count)], ["Path", d.workspace_dir],
       ["Retier support", d.retier_available ? "available" : "not in this version"]]
        .forEach(function (p) { kv.append(h("dt", { text: p[0] }), h("dd", { text: p[1] })); });
    }, fail);
  }

  function loadRules() {
    return api("/api/rules").then(function (d) {
      var capTxt = d.rules_cap ? " of " + fmt(d.rules_cap) + "-token session-start lane" : "";
      $("rules-summary").textContent = d.count + " active rules · Rules.md ≈ " + fmt(d.rules_md_tokens) + " tokens" + capTxt +
        " · " + d.fact_like_count + " over " + d.fact_threshold + " tokens (likely project facts)";
      var bar = $("rules-budget");
      if (d.rules_cap) {
        bar.hidden = false;
        bar.classList.toggle("over", d.rules_md_tokens > d.rules_cap);
        bar.firstElementChild.style.width = Math.min(100, (100 * d.rules_md_tokens) / d.rules_cap) + "%";
      } else bar.hidden = true;
      var ol = clear($("rules-list"));
      d.rules.forEach(function (r) {
        ol.append(h("li", { class: "item" + (r.looks_like_fact ? " fact" : ""), tabindex: "-1" },
          h("div", { class: "text", text: r.text }),
          h("div", { class: "meta-line" },
            h("span", { class: "tok" + (r.looks_like_fact ? " big" : ""), text: r.rule_tokens + " tok" }),
            r.looks_like_fact ? h("span", { class: "tag warn", text: "looks like a project fact" }) : null,
            idSpan(r.rule_id || r.card_id),
            h("span", { text: "ω " + r.omega }),
            h("span", { text: "recalled " + r.retrieval_count + "×" })),
          cardActions(r)));
      });
    }, fail);
  }

  function renderCards() {
    var q = $("cards-q").value.trim().toLocaleLowerCase("tr-TR");
    var list = state.cards.filter(function (c) {
      return !q || c.text.toLocaleLowerCase("tr-TR").indexOf(q) >= 0 || c.card_id.toLowerCase().indexOf(q) >= 0 ||
        (c.entities || []).join(" ").toLocaleLowerCase("tr-TR").indexOf(q) >= 0;
    });
    var ol = clear($("cards-list"));
    list.slice(0, 500).forEach(function (c) {
      ol.append(h("li", { class: "item" + (c.active ? "" : " inactive") },
        h("div", { class: "text", text: c.text }),
        h("div", { class: "meta-line" },
          tierTag(c.tier),
          c.active ? null : h("span", { class: "tag off", text: "inactive: " + (c.superseded_by || "archived") }),
          c.score !== undefined ? h("span", { class: "tok", text: "score " + c.score.toFixed(3) }) : null,
          h("span", { class: "tok", text: c.token_count + " tok" }),
          idSpan(c.card_id),
          h("span", { text: "ω " + c.omega }),
          h("span", { text: "recalled " + c.retrieval_count + "×" })),
        cardActions(c)));
    });
    if (!state.recallMode) {
      $("cards-summary").textContent = list.length + " of " + state.cards.length + " cards" + (list.length > 500 ? " (showing first 500)" : "");
    }
  }

  function loadCards() {
    state.recallMode = false;
    $("btn-clear-recall").hidden = true;
    var tier = $("cards-tier").value;
    var qs = "?tier=" + encodeURIComponent(tier) + ($("cards-inactive").checked ? "&inactive=1" : "");
    return api("/api/cards" + qs).then(function (d) { state.cards = d.cards; renderCards(); }, fail);
  }

  function runRecall() {
    var q = $("cards-q").value.trim();
    if (!q) { toast("Type a query to recall."); $("cards-q").focus(); return; }
    $("btn-recall").disabled = true;
    api("/api/recall?q=" + encodeURIComponent(q)).then(function (d) {
      state.recallMode = true;
      $("btn-clear-recall").hidden = false;
      state.cards = d.cards;
      var saved = $("cards-q").value;
      $("cards-q").value = "";
      renderCards();
      $("cards-q").value = saved;
      $("cards-summary").textContent = "Recall “" + d.query + "”: " + d.cards.length + " selected · " + d.pinned_rules.length +
        " pinned rules · budget " + (d.budget_rule_used + d.budget_dyn_used) + "/" + d.budget_total +
        (d.vault_notes.length ? " · " + d.vault_notes.length + " vault notes: " + d.vault_notes.map(function (v) { return v.path; }).join(", ") : "");
    }, fail).finally(function () { $("btn-recall").disabled = false; });
  }

  function threadItem(t) {
    var bits = [];
    if (t.state) bits.push(h("div", { class: "text", text: t.state }));
    var meta = h("div", { class: "meta-line" },
      h("span", { text: "updated " + (t.updated || "never") + (t.age_days !== null && t.age_days !== undefined ? " · " + t.age_days + "d ago" : "") }),
      t.owner ? h("span", { text: "owner " + t.owner }) : null,
      t.status ? h("span", { class: "tag off", text: t.status }) : null);
    var li = h("li", { class: "item" }, h("h4", { text: t.title }));
    bits.forEach(function (b) { li.append(b); });
    li.append(meta);
    if (t.next_step) li.append(h("div", { class: "body", text: "Next: " + t.next_step }));
    if (t.resolution) li.append(h("div", { class: "body", text: "Resolution: " + t.resolution }));
    return li;
  }
  function loadThreads() {
    return api("/api/threads").then(function (d) {
      $("threads-open-count").textContent = d.open.length;
      $("threads-closed-count").textContent = d.closed.length;
      var o = clear($("threads-open")), c = clear($("threads-closed"));
      d.open.forEach(function (t) { o.append(threadItem(t)); });
      d.closed.forEach(function (t) { c.append(threadItem(t)); });
    }, fail);
  }

  function loadSessions() {
    return api("/api/sessions").then(function (d) {
      $("sessions-summary").textContent = d.count + " session cards in Last-Session.md · " + fmt(d.chars) + " chars";
      var ol = clear($("sessions-list"));
      d.sessions.forEach(function (s) {
        ol.append(h("li", { class: "item" }, h("h4", { text: s.heading }), h("div", { class: "body", text: s.body || "(empty)" })));
      });
    }, fail);
  }

  function runDoctor() {
    var btn = $("btn-doctor");
    btn.disabled = true;
    btn.textContent = "Running…";
    api("/api/doctor").then(function (d) {
      var lines = ["status: " + d.status];
      (d.errors || []).forEach(function (e) { lines.push("[FAIL] " + e); });
      (d.warnings || []).forEach(function (w) { lines.push("[WARN] " + w); });
      (d.recommendations || []).forEach(function (r) { lines.push("[TIP]  " + r); });
      clear($("ov-doctor")).append(h("pre", { class: "doctor", text: lines.join("\n") }));
    }, fail).finally(function () { btn.disabled = false; btn.textContent = "Run full doctor"; });
  }

  // ---- navigation ----
  var loaders = { overview: loadOverview, rules: loadRules, cards: loadCards, threads: loadThreads, sessions: loadSessions };
  var order = ["overview", "rules", "cards", "threads", "sessions"];
  var current = "overview";

  function loadView(name, force) {
    if (!force && state.loaded[name]) return;
    state.loaded[name] = true;
    loaders[name]();
  }
  function show(name, focusTab) {
    current = name;
    order.forEach(function (n) {
      var tab = $("tab-" + n), sel = n === name;
      tab.setAttribute("aria-selected", sel ? "true" : "false");
      tab.tabIndex = sel ? 0 : -1;
      $("view-" + n).hidden = !sel;
    });
    if (focusTab) $("tab-" + name).focus();
    loadView(name, false);
    if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  }

  document.querySelectorAll(".tabs button").forEach(function (b) {
    b.addEventListener("click", function () { show(b.dataset.view); });
    b.addEventListener("keydown", function (e) {
      var i = order.indexOf(current);
      if (e.key === "ArrowRight") { e.preventDefault(); show(order[(i + 1) % order.length], true); }
      if (e.key === "ArrowLeft") { e.preventDefault(); show(order[(i + order.length - 1) % order.length], true); }
    });
  });
  $("btn-refresh").addEventListener("click", function () { state.loaded = {}; loadOverview(); loadView(current, true); toast("Refreshed"); });
  $("btn-doctor").addEventListener("click", runDoctor);
  $("cards-form").addEventListener("submit", function (e) { e.preventDefault(); runRecall(); });
  $("cards-q").addEventListener("input", function () { if (!state.recallMode) renderCards(); });
  $("cards-tier").addEventListener("change", loadCards);
  $("cards-inactive").addEventListener("change", loadCards);
  $("btn-clear-recall").addEventListener("click", loadCards);

  document.addEventListener("keydown", function (e) {
    if ($("dlg").open || e.ctrlKey || e.metaKey || e.altKey) return;
    var tag = (e.target.tagName || "").toLowerCase();
    var typing = tag === "input" || tag === "textarea" || tag === "select";
    if (typing) { if (e.key === "Escape") e.target.blur(); return; }
    if (e.key >= "1" && e.key <= "5") { show(order[Number(e.key) - 1], true); e.preventDefault(); }
    else if (e.key === "/") { show("cards"); $("cards-q").focus(); e.preventDefault(); }
    else if (e.key === "r") { $("btn-refresh").click(); }
  });

  if (!token) { banner("No viewer token. Open the exact URL printed by `exomind ui`."); return; }
  var initial = order.indexOf(location.hash.slice(1)) >= 0 ? location.hash.slice(1) : "overview";
  state.loaded.overview = true;
  loadOverview().then(function () { show(initial, false); });
})();
