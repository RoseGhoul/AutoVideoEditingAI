/* Auto Video Editing AI Studio — Frontend Controller (Phase 13) */

const state = {
  capabilities: null,
  projects: [],
  activeProjectId: null,
  activeProject: null,
  artifacts: null,
  pollTimer: null,
  browseTargetInputId: null,
  browseCurrentDir: "",
};

const $ = (id) => document.getElementById(id);

function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "#ef4444" : "#4f8cff";
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 3600);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!res.ok) {
    throw new Error((data && data.detail) || `HTTP ${res.status}`);
  }
  return data;
}

function fmtSec(sec) {
  if (sec == null || Number.isNaN(sec)) return "—";
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function parseTrackRolesInput(raw) {
  const out = {};
  if (!raw || !raw.trim()) return out;
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (!trimmed || !trimmed.includes(":")) continue;
    const [idx, role] = trimmed.split(":", 2);
    const num = parseInt(idx.trim(), 10);
    if (!Number.isNaN(num) && num >= 1) out[num] = role.trim().toLowerCase();
  }
  return out;
}

function formatTrackRoles(obj) {
  if (!obj) return "";
  return Object.entries(obj).map(([k, v]) => `${k}:${v}`).join(",");
}

function fillSelect(selectEl, items, includeAuto = false) {
  selectEl.innerHTML = "";
  if (includeAuto) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(auto)";
    selectEl.appendChild(opt);
  }
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    selectEl.appendChild(opt);
  }
}

async function loadCapabilities() {
  state.capabilities = await api("/api/capabilities");
  const c = state.capabilities;
  const pills = [];
  if (c.gpu_name) pills.push(`<span class="pill pill-ok">GPU: ${c.gpu_name}</span>`);
  pills.push(
    c.ollama_available
      ? `<span class="pill pill-ok">Ollama: ${c.ollama_models.slice(0, 2).join(", ") || "ready"}</span>`
      : `<span class="pill pill-muted">Ollama: offline</span>`
  );
  $("systemPills").innerHTML = pills.join("");

  fillSelect($("cfgProfile"), c.profiles);
  fillSelect($("newProjProfile"), c.profiles);
  fillSelect($("cfgPreset"), c.creative_presets, true);
  fillSelect($("cfgSubtitleStyle"), c.subtitle_styles, true);
  fillSelect($("cfgProvider"), c.llm_providers, true);
}

async function loadProjects() {
  state.projects = await api("/api/projects");
  renderProjectList();
  if (!state.activeProjectId && state.projects.length > 0) {
    await selectProject(state.projects[0].project_id);
  } else if (state.activeProjectId) {
    const exists = state.projects.some((p) => p.project_id === state.activeProjectId);
    if (!exists) {
      state.activeProjectId = null;
      state.activeProject = null;
      $("emptyWorkspace").classList.remove("hidden");
      $("projectWorkspace").classList.add("hidden");
    }
  }
}

function renderProjectList() {
  const el = $("projectList");
  if (!state.projects.length) {
    el.innerHTML = `<div class="empty-hint">No projects yet. Click <strong>+ New</strong> to begin.</div>`;
    return;
  }
  el.innerHTML = state.projects.map((p) => `
    <div class="project-item ${p.project_id === state.activeProjectId ? "active" : ""}" data-id="${p.project_id}">
      <div style="min-width:0;flex:1">
        <div class="project-item-name">${escapeHtml(p.name)}</div>
        <div class="project-item-sub">${escapeHtml(p.config.profile_name)} · <span class="badge badge-${p.job.status}">${p.job.status}</span></div>
      </div>
      <button class="btn btn-ghost btn-xs btn-del-proj" data-del="${p.project_id}" title="Delete project">✕</button>
    </div>
  `).join("");

  el.querySelectorAll(".project-item").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e.target.closest(".btn-del-proj")) return;
      selectProject(row.dataset.id);
    });
  });
  el.querySelectorAll(".btn-del-proj").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const pid = btn.dataset.del;
      if (!confirm("Delete this Studio project? (Original video files are never touched.)")) return;
      await api(`/api/projects/${pid}`, { method: "DELETE" });
      showToast("Project deleted.");
      await loadProjects();
    });
  });
}

async function selectProject(projectId) {
  state.activeProjectId = projectId;
  state.activeProject = await api(`/api/projects/${projectId}`);
  $("emptyWorkspace").classList.add("hidden");
  $("projectWorkspace").classList.remove("hidden");
  renderProjectList();
  populateProjectUI(state.activeProject);
  await Promise.all([
    refreshArtifacts(),
    refreshPersonalization(state.activeProject.config.personal_profile_id || "default"),
  ]);
  managePolling();
}

function populateProjectUI(p) {
  $("projTitle").textContent = p.name;
  $("projVideoPath").textContent = p.config.source_video_path;
  const badge = $("projStatusBadge");
  badge.textContent = p.job.status;
  badge.className = `badge badge-${p.job.status}`;

  const running = p.job.status === "running" || p.job.status === "queued";
  $("btnRunResume").disabled = running;
  $("btnRunForce").disabled = running;
  $("btnCancelJob").classList.toggle("hidden", !running);

  // KPI strip
  const r = p.results;
  $("kpiSource").textContent = r.source_duration_seconds ? fmtSec(r.source_duration_seconds) : "—";
  $("kpiEdited").textContent = r.edited_duration_seconds ? fmtSec(r.edited_duration_seconds) : "—";
  $("kpiClips").textContent = r.clip_count ? `${r.clip_count} / ${r.candidate_count}` : "—";
  $("kpiSubSfx").textContent = (r.subtitle_cue_count || r.sfx_placed_count) ? `${r.subtitle_cue_count} / ${r.sfx_placed_count}` : "—";
  $("kpiQa").textContent = r.qa_final_score != null ? `${r.qa_initial_score?.toFixed(0)} → ${r.qa_final_score.toFixed(0)}` : "—";
  $("kpiReview").textContent = `${r.human_review_count} items`;

  // Config form
  $("cfgVideo").value = p.config.source_video_path || "";
  $("cfgProfile").value = p.config.profile_name || "gameplay";
  $("cfgPreset").value = p.config.creative_preset || "";
  $("cfgSubtitleStyle").value = p.config.subtitle_style || "";
  $("cfgTargetDur").value = p.config.target_duration_seconds || "";
  $("cfgKeepFull").checked = Boolean(p.config.keep_full_video);
  $("cfgTargetDur").disabled = Boolean(p.config.keep_full_video);
  $("cfgIntensity").value = p.config.effect_intensity != null ? p.config.effect_intensity : 1.0;
  $("cfgIntensityVal").textContent = p.config.effect_intensity != null ? p.config.effect_intensity.toFixed(2) : "auto";
  $("cfgPersonalProfile").value = p.config.personal_profile_id || "default";
  $("cfgTrackRoles").value = formatTrackRoles(p.config.track_role_overrides);
  $("cfgProvider").value = p.config.director_provider || "";
  $("cfgInstruction").value = p.config.user_instruction || "";
  $("cfgOcr").checked = Boolean(p.config.ocr_enabled);
  $("cfgAutoFix").checked = Boolean(p.config.auto_fix_qa);

  // Export defaults
  if (!$("expResolveProj").value) $("expResolveProj").value = `AVE_${p.name.replace(/\W+/g, "_").slice(0, 22)}`;
  if (!$("expResolveTl").value) $("expResolveTl").value = `AVE_Studio_${p.config.profile_name}`;

  renderJobProgress(p.job);
  renderArtifactPaths(p.results);
}

function renderJobProgress(job) {
  $("jobPctLabel").textContent = `${Math.round(job.progress_pct || 0)}%`;
  $("jobProgressFill").style.width = `${Math.min(100, job.progress_pct || 0)}%`;
  $("checkpointList").innerHTML = (job.checkpoints || []).map((cp) => `
    <div class="cp-row">
      <div>
        <div class="cp-title">${escapeHtml(cp.label)}</div>
        <div class="cp-msg">${escapeHtml(cp.message || (cp.status === "pending" ? "Waiting..." : cp.status))}</div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        ${cp.elapsed_seconds ? `<span class="mono muted">${cp.elapsed_seconds.toFixed(1)}s</span>` : ""}
        <span class="badge badge-${cp.status}">${cp.status}</span>
      </div>
    </div>
  `).join("");
  $("jobLogs").textContent = (job.logs && job.logs.length) ? job.logs.join("\n") : "No logs yet.";
}

function renderArtifactPaths(r) {
  const items = [
    ["EDM JSON", r.corrected_edm_path || r.edm_path],
    ["Combined Subtitles (.srt)", r.srt_path],
    ...Object.entries(r.per_track_srt_paths || {}).map(([tIdx, pth]) => [`Track ${tIdx} Subtitles (.srt)`, pth]),
    ["QA Audit Report", r.audit_report_md_path],
    ["Preview MP4", r.preview_mp4_path],
    ["Last Resolve Export", r.last_resolve_project ? `${r.last_resolve_project} / ${r.last_resolve_timeline}` : null],
  ].filter(([, v]) => Boolean(v));
  $("artifactPaths").innerHTML = items.length
    ? items.map(([k, v]) => `<div><strong>${k}:</strong> <span class="mono muted">${escapeHtml(v)}</span></div>`).join("")
    : `<div class="empty-hint">Run the pipeline to generate editable artifacts.</div>`;

  if (r.preview_mp4_path && state.activeProjectId) {
    $("videoPlayerWrap").innerHTML = `
      <video controls src="/api/projects/${state.activeProjectId}/preview.mp4?t=${Date.now()}"></video>
    `;
  }
}

async function refreshArtifacts() {
  if (!state.activeProjectId) return;
  const a = await api(`/api/projects/${state.activeProjectId}/artifacts`);
  state.artifacts = a;
  renderTimelineAndClips(a);
  renderHighlights(a);
  renderQaAndReviews(a);
  renderCreativeAndAudio(a);
}

function renderTimelineAndClips(a) {
  const clips = a.clips || [];
  const total = Math.max(1, a.total_output_seconds || 1);
  $("timelineStrip").innerHTML = clips.length
    ? clips.map((c) => {
        const dur = Math.max(0.1, c.output_end_seconds - c.output_start_seconds);
        const pct = Math.max(4, (dur / total) * 100);
        const roleCls = ["climax", "payoff", "hook", "action", "setup", "explanation"].includes(c.beat_role)
          ? `role-${c.beat_role}` : "role-other";
        return `<div class="tl-seg ${roleCls}" style="flex:${pct}" title="${c.clip_id} (${c.beat_role}) ${fmtSec(c.source_start_seconds)}-${fmtSec(c.source_end_seconds)}">${c.clip_id}</div>`;
      }).join("")
    : `<div class="empty-hint" style="padding:4px 8px;">Run the pipeline to generate the rough-cut timeline.</div>`;

  const narr = state.activeProject?.results?.narrative_summary;
  if (narr) {
    $("narrativeBox").textContent = `AI Director Vision: ${narr}`;
    $("narrativeBox").classList.remove("hidden");
  } else {
    $("narrativeBox").classList.add("hidden");
  }

  $("clipsTbody").innerHTML = clips.length
    ? clips.map((c) => `
      <tr>
        <td class="mono"><strong>${escapeHtml(c.clip_id)}</strong></td>
        <td><span class="badge badge-idle">${escapeHtml(c.beat_role)}</span></td>
        <td class="mono">${fmtSec(c.source_start_seconds)}–${fmtSec(c.source_end_seconds)}</td>
        <td class="mono">${fmtSec(c.output_start_seconds)}–${fmtSec(c.output_end_seconds)}</td>
        <td>${escapeHtml(c.transcript_excerpt || c.reason || "")}</td>
        <td>
          <div class="action-group">
            <button class="btn btn-secondary btn-xs" onclick="sendOverride('clip','${c.clip_id}','approve')">Keep</button>
            <button class="btn btn-secondary btn-xs" onclick="sendOverride('clip','${c.clip_id}','extend',2.0)">+2s</button>
            <button class="btn btn-secondary btn-xs" onclick="sendOverride('clip','${c.clip_id}','shorten',2.0)">-2s</button>
            <button class="btn btn-danger btn-xs" onclick="sendOverride('clip','${c.clip_id}','reject')">Cut</button>
          </div>
        </td>
      </tr>
    `).join("")
    : `<tr><td colspan="6" class="empty-hint">No clips generated yet.</td></tr>`;
}

function renderHighlights(a) {
  const cands = a.candidates || [];
  $("highlightsTbody").innerHTML = cands.length
    ? cands.slice(0, 25).map((c) => `
      <tr>
        <td class="mono">#${c.rank} (${escapeHtml(c.candidate_id)})</td>
        <td class="mono">${fmtSec(c.start_seconds)}–${fmtSec(c.end_seconds)}</td>
        <td><strong>${c.score.toFixed(2)}</strong></td>
        <td class="mono">V:${c.breakdown.vocal_excitement.toFixed(2)} · T:${c.breakdown.transcript_importance.toFixed(2)} · Vis:${c.breakdown.visual_activity.toFixed(2)}</td>
        <td>${escapeHtml((c.transcript_excerpt || c.explanation || "").slice(0, 110))}</td>
        <td>
          <div class="action-group">
            <button class="btn btn-secondary btn-xs" onclick="sendOverride('highlight','${c.candidate_id}','approve')">Approve</button>
            <button class="btn btn-danger btn-xs" onclick="sendOverride('highlight','${c.candidate_id}','reject')">Reject</button>
          </div>
        </td>
      </tr>
    `).join("")
    : `<tr><td colspan="6" class="empty-hint">No candidate highlights available yet.</td></tr>`;
}

function renderQaAndReviews(a) {
  const qa = a.qa_summary;
  if (!qa) {
    $("qaVerdictBadge").textContent = "—";
    $("qaVerdictBadge").className = "badge badge-idle";
    $("qaSummaryBody").innerHTML = `<div class="empty-hint">Run the pipeline to perform the Phase 11 Quality Audit.</div>`;
    $("humanReviewList").innerHTML = `<div class="empty-hint">No human review items yet.</div>`;
    return;
  }
  $("qaVerdictBadge").textContent = qa.passed ? "PASS" : "REVIEW";
  $("qaVerdictBadge").className = `badge ${qa.passed ? "badge-pass" : "badge-review"}`;
  $("qaSummaryBody").innerHTML = `
    <div style="margin-bottom:10px;">
      Quality Score: <strong>${qa.initial_score.toFixed(1)} → ${qa.final_score.toFixed(1)} / 100</strong>
      (${qa.iterations_run} auto-correction pass${qa.iterations_run === 1 ? "" : "es"})
    </div>
    <div class="section-header" style="margin:8px 0;">Applied Auto-Fixes (${qa.corrective_actions.length})</div>
    <div class="compact-list">
      ${qa.corrective_actions.length
        ? qa.corrective_actions.map((act) => `<div class="compact-item"><span><strong>${escapeHtml(act.action_type)}</strong> · ${escapeHtml(act.target_id)}</span><span class="muted">${escapeHtml(act.reason)}</span></div>`).join("")
        : `<div class="empty-hint">No fixes were needed.</div>`}
    </div>
  `;

  const revs = qa.human_review_items || [];
  $("humanReviewList").innerHTML = revs.length
    ? revs.map((r) => `
      <div class="review-item">
        <div>
          <div><strong>${escapeHtml(r.review_id)}</strong> · <span class="mono">@${fmtSec(r.output_time_seconds)}</span> (conf ${r.confidence.toFixed(2)})</div>
          <div class="muted" style="margin:3px 0;">${escapeHtml(r.prompt_question)}</div>
          <div style="font-size:11px;color:#93c5fd;">Recommended: ${escapeHtml(r.recommended_choice)}</div>
        </div>
        <div class="action-group">
          <button class="btn btn-primary btn-xs" onclick="sendOverride('human_review','${r.target_id}','approve')">Approve</button>
          <button class="btn btn-danger btn-xs" onclick="sendOverride('human_review','${r.target_id}','reject')">Reject</button>
        </div>
      </div>
    `).join("")
    : `<div class="empty-hint">All editorial decisions cleared confidence thresholds cleanly.</div>`;
}

function renderCreativeAndAudio(a) {
  const sfx = a.sfx_decisions || [];
  $("sfxList").innerHTML = sfx.length
    ? sfx.map((d) => `
      <div class="compact-item">
        <div>
          <div><strong>${escapeHtml(d.asset_title || d.asset_id)}</strong> <span class="mono muted">@${fmtSec(d.output_start_seconds)}</span></div>
          <div class="muted" style="font-size:11px;">${escapeHtml(d.reason || "")}</div>
        </div>
        <div class="action-group">
          <button class="btn btn-secondary btn-xs" onclick="sendOverride('sfx','${d.asset_id}','prefer_sfx')">Fav</button>
          <button class="btn btn-danger btn-xs" onclick="sendOverride('sfx','${d.asset_id}','block_sfx')">Block</button>
        </div>
      </div>
    `).join("")
    : `<div class="empty-hint">No SFX placed yet.</div>`;

  const am = a.audio_mix;
  $("audioMixSummary").innerHTML = am
    ? `Target: <strong>${am.target_integrated_lufs.toFixed(1)} LUFS</strong> · Voice: <strong>${am.voice_gain_db >= 0 ? "+" : ""}${am.voice_gain_db.toFixed(1)} dB</strong> · Game: <strong>${am.game_gain_db >= 0 ? "+" : ""}${am.game_gain_db.toFixed(1)} dB</strong> · Duck Windows: <strong>${am.duck_windows.length}</strong>`
    : `<span class="muted">Audio mix plan will appear after Phase 10 runs.</span>`;

  const vfx = a.visual_effects || [];
  $("vfxList").innerHTML = vfx.length
    ? vfx.map((fx) => `
      <div class="compact-item">
        <div><strong>${escapeHtml(fx.effect_type)}</strong> (${fx.zoom_factor.toFixed(2)}x) <span class="mono muted">@${fmtSec(fx.output_start_seconds)}</span></div>
        <span class="muted" style="font-size:11px;">${escapeHtml(fx.resolve_strategy)}</span>
      </div>
    `).join("")
    : `<div class="empty-hint">No visual effects planned yet.</div>`;
}

async function refreshPersonalization(profileId) {
  try {
    const rep = await api(`/api/personalization/${encodeURIComponent(profileId || "default")}`);
    const p = rep.profile;
    const m = p.preference_model;
    $("personalizationBody").innerHTML = `
      <div>Profile: <strong>${escapeHtml(p.profile_id)}</strong> (${p.total_feedback_events} events)</div>
      <div>Pacing: <strong>${p.pacing_duration_multiplier.toFixed(2)}x</strong> · SFX Freq: <strong>${p.sfx_frequency_multiplier.toFixed(2)}x</strong></div>
      <div>Fav SFX: <strong>${p.preferred_sfx_ids.length}</strong> · Blocked: <strong>${p.blocked_sfx_ids.length}</strong></div>
      <div>ML Ranker: <strong>${m && m.activated ? `ACTIVE (AUC ${m.val_roc_auc.toFixed(2)})` : "Cold-start / Gated"}</strong></div>
    `;
  } catch (err) {
    $("personalizationBody").textContent = err.message;
  }
}

window.sendOverride = async function (targetType, targetId, action, deltaSeconds = 0.0) {
  if (!state.activeProjectId) return;
  try {
    const res = await api(`/api/projects/${state.activeProjectId}/overrides`, {
      method: "POST",
      body: JSON.stringify({
        target_type: targetType,
        target_id: targetId,
        action,
        delta_seconds: deltaSeconds,
        record_personalization: true,
      }),
    });
    state.activeProject = res.project;
    populateProjectUI(res.project);
    await Promise.all([
      refreshArtifacts(),
      refreshPersonalization(res.project.config.personal_profile_id || "default"),
    ]);
    showToast(`Applied override '${action}' on ${targetId} & recorded personalization feedback.`);
  } catch (err) {
    showToast(err.message, true);
  }
};

function managePolling() {
  clearInterval(state.pollTimer);
  if (!state.activeProjectId || !state.activeProject) return;
  const st = state.activeProject.job.status;
  if (st === "running" || st === "queued") {
    state.pollTimer = setInterval(async () => {
      try {
        const fresh = await api(`/api/projects/${state.activeProjectId}`);
        state.activeProject = fresh;
        populateProjectUI(fresh);
        if (fresh.job.status !== "running" && fresh.job.status !== "queued") {
          clearInterval(state.pollTimer);
          await loadProjects();
          await refreshArtifacts();
          showToast(`Pipeline ${fresh.job.status}.`, fresh.job.status === "failed");
        }
      } catch {
        clearInterval(state.pollTimer);
      }
    }, 1500);
  }
}

function gatherConfigFromForm() {
  const keepFull = $("cfgKeepFull").checked;
  const td = $("cfgTargetDur").value.trim();
  return {
    source_video_path: $("cfgVideo").value.trim(),
    profile_name: $("cfgProfile").value,
    creative_preset: $("cfgPreset").value || null,
    subtitle_style: $("cfgSubtitleStyle").value || null,
    target_duration_seconds: (!keepFull && td) ? parseFloat(td) : null,
    keep_full_video: keepFull,
    effect_intensity: parseFloat($("cfgIntensity").value),
    user_instruction: $("cfgInstruction").value.trim(),
    personal_profile_id: $("cfgPersonalProfile").value.trim() || "default",
    director_provider: $("cfgProvider").value || null,
    track_role_overrides: parseTrackRolesInput($("cfgTrackRoles").value),
    ocr_enabled: $("cfgOcr").checked,
    auto_fix_qa: $("cfgAutoFix").checked,
  };
}

/* File Browser Modal */
async function openBrowser(targetInputId) {
  state.browseTargetInputId = targetInputId;
  const quick = state.capabilities?.default_browse_dirs || [];
  $("browseQuickDirs").innerHTML = quick.map((d) =>
    `<button class="btn btn-secondary btn-xs" onclick="browseDir('${d.replace(/\\/g, "\\\\")}')">${escapeHtml(d)}</button>`
  ).join("");
  $("browseModal").classList.remove("hidden");
  await browseDir(quick[0] || "");
}

window.browseDir = async function (path) {
  try {
    const res = await api(`/api/browse?path=${encodeURIComponent(path || "")}`);
    state.browseCurrentDir = res.current_dir;
    $("browsePathInput").value = res.current_dir;
    $("btnBrowseUp").disabled = !res.parent_dir;
    $("btnBrowseUp").onclick = () => res.parent_dir && browseDir(res.parent_dir);

    const rows = [
      ...res.directories.map((d) => `<div class="browse-row" onclick="browseDir('${d.path.replace(/\\/g, "\\\\")}')"><span>📁 ${escapeHtml(d.name)}</span><span class="muted">Folder</span></div>`),
      ...res.videos.map((v) => `<div class="browse-row" onclick="pickVideo('${v.path.replace(/\\/g, "\\\\")}')"><span>🎬 ${escapeHtml(v.name)}</span><span class="mono muted">${v.size_mb} MB</span></div>`),
    ];
    $("browseList").innerHTML = rows.length ? rows.join("") : `<div class="empty-hint">No subfolders or video files here.</div>`;
  } catch (err) {
    showToast(err.message, true);
  }
};

window.pickVideo = function (path) {
  if (state.browseTargetInputId) $(state.browseTargetInputId).value = path;
  $("browseModal").classList.add("hidden");
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function wireEvents() {
  // Tabs
  $("studioTabs").querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("studioTabs").querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  $("cfgIntensity").addEventListener("input", (e) => {
    $("cfgIntensityVal").textContent = parseFloat(e.target.value).toFixed(2);
  });
  $("cfgKeepFull").addEventListener("change", (e) => {
    $("cfgTargetDur").disabled = e.target.checked;
  });
  $("newProjKeepFull").addEventListener("change", (e) => {
    $("newProjTargetDur").disabled = e.target.checked;
  });

  // New project modal
  const openNew = () => $("newProjectModal").classList.remove("hidden");
  const closeNew = () => $("newProjectModal").classList.add("hidden");
  $("btnNewProject").addEventListener("click", openNew);
  $("btnHeroNew").addEventListener("click", openNew);
  $("btnCloseNewModal").addEventListener("click", closeNew);
  $("btnCancelNewModal").addEventListener("click", closeNew);
  $("btnBrowseNewVideo").addEventListener("click", () => openBrowser("newProjVideo"));
  $("btnBrowseVideo").addEventListener("click", () => openBrowser("cfgVideo"));
  $("btnCloseBrowse").addEventListener("click", () => $("browseModal").classList.add("hidden"));
  $("btnBrowseGo").addEventListener("click", () => browseDir($("browsePathInput").value));

  $("btnCreateProjectSubmit").addEventListener("click", async () => {
    const name = $("newProjName").value.trim();
    const video = $("newProjVideo").value.trim();
    if (!name || !video) return showToast("Project name and video path are required.", true);
    try {
      const keepFull = $("newProjKeepFull").checked;
      const td = $("newProjTargetDur").value.trim();
      const created = await api("/api/projects", {
        method: "POST",
        body: JSON.stringify({
          name,
          config: {
            source_video_path: video,
            profile_name: $("newProjProfile").value || "gameplay",
            target_duration_seconds: (!keepFull && td) ? parseFloat(td) : null,
            keep_full_video: keepFull,
            track_role_overrides: parseTrackRolesInput($("newProjTrackRoles").value),
            user_instruction: $("newProjInstruction").value.trim(),
          },
        }),
      });
      closeNew();
      $("newProjName").value = "";
      await loadProjects();
      await selectProject(created.project_id);
      showToast(`Created project '${created.name}'.`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btnSaveConfig").addEventListener("click", async () => {
    if (!state.activeProjectId) return;
    try {
      const updated = await api(`/api/projects/${state.activeProjectId}`, {
        method: "PATCH",
        body: JSON.stringify({ config: gatherConfigFromForm() }),
      });
      state.activeProject = updated;
      populateProjectUI(updated);
      showToast("Project configuration saved.");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  async function triggerRun(force) {
    if (!state.activeProjectId) return;
    try {
      await api(`/api/projects/${state.activeProjectId}`, {
        method: "PATCH",
        body: JSON.stringify({ config: gatherConfigFromForm() }),
      });
      const updated = await api(`/api/projects/${state.activeProjectId}/run`, {
        method: "POST",
        body: JSON.stringify({ resume_from_checkpoint: !force, force }),
      });
      state.activeProject = updated;
      populateProjectUI(updated);
      managePolling();
      showToast(force ? "Started full pipeline re-run." : "Started / resumed pipeline from checkpoints.");
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("btnRunResume").addEventListener("click", () => triggerRun(false));
  $("btnRunForce").addEventListener("click", () => triggerRun(true));
  $("btnCancelJob").addEventListener("click", async () => {
    if (!state.activeProjectId) return;
    try {
      const updated = await api(`/api/projects/${state.activeProjectId}/cancel`, { method: "POST" });
      state.activeProject = updated;
      populateProjectUI(updated);
      showToast("Cancellation requested (completed checkpoints preserved).");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  async function renderPreview() {
    if (!state.activeProjectId) return;
    showToast("Rendering playable MP4 preview via FFmpeg...");
    try {
      const res = await api(`/api/projects/${state.activeProjectId}/export/preview`, { method: "POST" });
      state.activeProject = res.project;
      populateProjectUI(res.project);
      showToast("MP4 preview ready!");
    } catch (err) {
      showToast(err.message, true);
    }
  }
  $("btnRenderPreview").addEventListener("click", renderPreview);
  $("btnRenderPreview2").addEventListener("click", renderPreview);

  async function exportResolve() {
    if (!state.activeProjectId) return;
    showToast("Connecting to DaVinci Resolve Studio...");
    try {
      const res = await api(`/api/projects/${state.activeProjectId}/export/resolve`, {
        method: "POST",
        body: JSON.stringify({
          project_name: $("expResolveProj").value.trim() || null,
          timeline_name: $("expResolveTl").value.trim() || null,
        }),
      });
      state.activeProject = res.project;
      populateProjectUI(res.project);
      showToast(`Exported timeline '${res.timeline_name}' into DaVinci Resolve!`);
    } catch (err) {
      showToast(err.message, true);
    }
  }
  $("btnExportResolve").addEventListener("click", exportResolve);
  $("btnExportResolve2").addEventListener("click", exportResolve);

  $("btnRefreshPers").addEventListener("click", () => {
    refreshPersonalization(state.activeProject?.config?.personal_profile_id || "default");
  });
}

async function init() {
  wireEvents();
  await loadCapabilities();
  await loadProjects();
}

init().catch((err) => showToast(`Studio init error: ${err.message}`, true));
