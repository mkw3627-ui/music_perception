/*!
 * neko_alive.js — 桌宠「活气」层（为她所听随附）
 *
 * 只在「她在唱歌」时工作（口型轨 active）；平时完全不碰桌面，主程序原样。
 * 演唱模式（全屏舞台）只叠耳朵/尾巴；清唱模式（没有舞台、人物留在桌面）做全套。
 *
 * 主程序待机时只有一段 4 秒的脸部循环 + 很慢的原生呼吸，耳朵和尾巴的物理虽然在，
 * 但输入几乎不变：Blue cat 的尾巴物理只吃 ParamBreath（实测 0~0.29），耳朵物理吃
 * 眨眼和头部角度——结果是耳朵像焊在头上、尾巴像挂件。这一层补四件事：
 *
 *   1. 全身微动 + 情绪姿态：写在物理之前（afterMotionUpdate），头发/耳朵/裙摆的物理
 *      会跟着动；开心歪头轻晃、难过低头放慢、生气前倾短促、惊讶后仰。
 *   2. 尾巴：在物理输出上叠一条沿链传播的摆动波，频率/幅度由情绪和说话决定。
 *   3. 耳朵：阻尼振荡式的「抖耳」，触发概率随情绪、说话、刚换表情而变（不是固定间隔）。
 *   4. 说话口型：用主程序已有的共振峰分析器（FormantLipSyncAnalyzer）读语音，
 *      分出 a/i/u/e/o，驱动嘴的开合 + 嘴形（以及模型自带的 ParamA/I/U/E/O）。
 *
 * 用哪些参数全部交给适配层（param_adapter.js / NekoParamAdapter）：头身嘴走语义通道，
 * 耳朵尾巴走 attachPhysics（按 physics3 组名 + cdi3 显示名认）。模型没有的部分自动跳过，
 * 换模型自动重建。
 * 演唱舞台、音乐律动期间让位。关闭：localStorage['nekoAlive.off']='1'。
 * 诊断：主窗口执行 window.__nekoAlive()。
 */
(function () {
  'use strict';
  if (typeof window === 'undefined' || window.__nekoAliveLoaded) return;
  window.__nekoAliveLoaded = true;

  var REV = 'alive-4';
  var TAU = Math.PI * 2;

  // ---------------------------------------------------------------- 情绪表
  // sway: 全身微动幅度倍率；speed: 微动速度倍率；pose: 头/身姿态偏移（参考单位：头 ±30，身 ±10）
  // tail: [幅度(半量程比例), 频率Hz]；ear: 每秒抖耳期望次数、单次幅度倍率
  var MOODS = {
    neutral:   { sway: 1.0, speed: 1.0, pose: { hx: 0, hy: 0, hz: 0, bx: 0, bz: 0 }, tail: [0.22, 0.45], ear: [0.18, 1.0] },
    happy:     { sway: 1.5, speed: 1.6, pose: { hx: 0, hy: 3, hz: 7, bx: 0, bz: 2 }, tail: [0.42, 1.25], ear: [0.45, 1.2] },
    sad:       { sway: 0.5, speed: 0.55, pose: { hx: 0, hy: -11, hz: -3, bx: 0, bz: -1 }, tail: [0.08, 0.22], ear: [0.05, 0.5] },
    angry:     { sway: 1.1, speed: 2.0, pose: { hx: 0, hy: -5, hz: 0, bx: 2, bz: 0 }, tail: [0.38, 2.3], ear: [0.30, 1.4] },
    surprised: { sway: 0.7, speed: 1.3, pose: { hx: 0, hy: 8, hz: 0, bx: -2, bz: 0 }, tail: [0.30, 0.9], ear: [0.60, 1.6] },
    fear:      { sway: 0.6, speed: 2.4, pose: { hx: 0, hy: -6, hz: -2, bx: -1, bz: 0 }, tail: [0.12, 2.8], ear: [0.40, 0.8] }
  };
  var MOOD_ALIAS = { joy: 'happy', excited: 'happy', love: 'happy', shy: 'happy', calm: 'neutral',
    sorrow: 'sad', cry: 'sad', mad: 'angry', surprise: 'surprised', scared: 'fear', afraid: 'fear' };

  // 元音 → [开合(0..1), 嘴形(-1 噘/窄 .. +1 咧/笑)]
  var VISEME = { aa: [1.0, 0.15], ih: [0.32, 0.75], ee: [0.55, 0.5], oh: [0.78, -0.55], ou: [0.35, -1.0] };

  // ---------------------------------------------------------------- 工具
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function now() { return (typeof performance !== 'undefined' ? performance.now() : Date.now()) / 1000; }
  function off() { try { return localStorage.getItem('nekoAlive.off') === '1'; } catch (e) { return false; } }
  // 平滑噪声：几条无理频率正弦叠加（够用、无分配）
  function noise(t, seed) {
    return (Math.sin(t * 0.731 + seed) * 0.5 + Math.sin(t * 1.379 + seed * 2.1) * 0.3 + Math.sin(t * 2.113 + seed * 3.7) * 0.2);
  }
  function mgr() { return window.live2dManager || null; }

  // ---------------------------------------------------------------- 模型绑定
  var S = {
    im: null, core: null, rig: null, rigFor: '', t0: now(), last: now(),
    mood: 'neutral', moodSince: now(), pose: { hx: 0, hy: 0, hz: 0, bx: 0, bz: 0 },
    applied: {},          // 物理前写入的偏移：id -> {off, left}
    tailPhase: 0, tailAmp: 0, tailFreq: 0.45,
    ears: [],             // 抖耳振子 {t0, amp, side}
    nextEarCheck: 0,
    speechEnv: 0, speechPrev: 0, nod: 0, nodVel: 0,
    formant: null, formantSrc: null, vis: null, lipW: 0,
    stats: { frames: 0, twitches: 0, yield: '' }
  };

  function adapter() { return window.NekoParamAdapter || null; }

  // 一个通道 → 渲染时要用的 {id, idx, min, max, def}（直接用适配层认出来的参数）
  function chanInfo(A, core, ch) {
    var p = A.profile(core), m = p && p.map[ch];
    return m ? { id: m.id, idx: m.idx, min: m.lo, max: m.hi, def: m.def, half: (m.hi - m.lo) / 2 } : null;
  }

  // 耳朵 / 尾巴 / 嘴 / 元音都从适配层拿（NekoParamAdapter：按标准 ID、cdi3 名字、physics3 组名认，
  // 认不出就是空，后面的代码对空集合什么都不做——没耳朵没尾巴的模型自动跳过这一部分）。
  function buildRig(model) {
    var im = model.internalModel, core = im.coreModel;
    var A = adapter();
    var empty = { tail: [], ear: [], groups: { tail: [], ear: [] }, mouth: {}, vowels: {} };
    if (!A || !A.attachPhysics) return Promise.resolve(empty);
    var settings = im.settings || {};
    var json = settings.json || {};
    var fr = json.FileReferences || {};
    var base = (settings.url || '').replace(/[^/]*$/, '');
    var get = function (rel) {
      return rel ? fetch(base + rel, { cache: 'force-cache' }).then(function (r) { return r.json(); }).catch(function () { return null; })
        : Promise.resolve(null);
    };
    var lm = mgr();
    var di = lm && lm._displayInfo && lm._displayInfo.Parameters ? Promise.resolve(lm._displayInfo) : get(fr.DisplayInfo);
    return Promise.all([get(fr.Physics), di]).then(function (res) {
      var phys = res[0], display = res[1];
      if (display && A.attachInfo) {
        // 名字表补全通道映射（宿主那边已经做过的话这一步只是重建缓存，结果一样）
        try { A.attachInfo(core, { settings: json, displayInfo: display, name: settings.name || '' }); } catch (e) { }
      }
      var r = phys ? A.attachPhysics(core, phys, display) : null;
      var rig = { tail: [], ear: [], groups: (r && r.groups) || { tail: [], ear: [] }, mouth: {}, vowels: {} };
      if (r) {
        var chainOf = {}, n = 0;
        r.tail.forEach(function (x) {
          if (!(x.group in chainOf)) chainOf[x.group] = n++;
          rig.tail.push({ id: x.id, idx: x.idx, min: x.lo, max: x.hi, half: x.half, seg: x.seg, w: x.w, chain: chainOf[x.group] });
        });
        r.ear.forEach(function (x) {
          rig.ear.push({ id: x.id, idx: x.idx, min: x.lo, max: x.hi, half: x.half, seg: x.seg, w: x.w, side: x.side });
        });
      }
      rig.mouth.open = chanInfo(A, core, 'mouthOpen');
      rig.mouth.form = chanInfo(A, core, 'mouthForm');
      [['aa', 'vowelA'], ['ih', 'vowelI'], ['ou', 'vowelU'], ['ee', 'vowelE'], ['oh', 'vowelO']].forEach(function (v) {
        var info = chanInfo(A, core, v[1]);
        // 开合本身落在 ParamA 上的模型（没有 MouthOpenY，适配层用 ParamA 顶替）不再当元音写
        if (info && !(rig.mouth.open && rig.mouth.open.id === info.id)) rig.vowels[v[0]] = info;
      });
      return rig;
    }).catch(function () { return empty; });
  }

  function bind() {
    var lm = mgr();
    var model = lm && lm.currentModel;
    var im = model && model.internalModel;
    if (!im || !im.coreModel) return;
    if (S.im === im) return;
    unbind();
    S.im = im; S.core = im.coreModel; S.applied = {}; S.rig = null;
    var url = (im.settings && im.settings.url) || '';
    S.rigFor = url;
    buildRig(model).then(function (rig) { if (S.im === im) S.rig = rig; });
    im.on('afterMotionUpdate', prePhysics);
    im.on('beforeModelUpdate', postPhysics);
    try { lm.setTemporaryPoseOverride('nekoAliveMouth', mouthFinal, { priority: 45 }); } catch (e) { /* 旧宿主 */ }
  }
  function unbind() {
    if (S.im) {
      try { S.im.off('afterMotionUpdate', prePhysics); } catch (e) { }
      try { S.im.off('beforeModelUpdate', postPhysics); } catch (e) { }
    }
    var lm = mgr();
    try { if (lm && lm.clearTemporaryPoseOverride) lm.clearTemporaryPoseOverride('nekoAliveMouth'); } catch (e) { }
    S.im = null; S.core = null; S.rig = null;
  }

  // ---------------------------------------------------------------- 状态
  // 2026-11-29 用户要求：桌面平时一律不动（主程序原本的待机、物理、口型保持原样），
  // 只有「她在唱歌」时才接管。唱歌有两种：
  //   · 演唱模式：全屏舞台在演 → 舞台按歌编排全身，这里只经 __nekoAliveStage 叠耳朵/尾巴；
  //   · 清唱模式：没有舞台（用户点 ✕ 关掉背景/文字/运镜，或舞台没起来），歌还在唱 → 人物留在
  //     桌面上，这一层在桌面上做全身微动 + 耳朵/尾巴 + 唱歌口型。
  function singing() {
    try { var L = window.__nekoMusicLips; return !!(L && L.active); } catch (e) { return false; }
  }
  function yieldReason() {
    if (off()) return 'off';
    try { if (document.body && document.body.classList.contains('neko-solo-stage')) return 'stage'; } catch (e) { }
    if (!singing()) return 'idle';
    var c = document.getElementById('live2d-canvas');
    if (c && c.style.visibility === 'hidden') return 'hidden';
    return '';
  }
  function grooveActive() {
    try { var d = window.__nekoMusicGrooveDbg; return !!(d && d.active); } catch (e) { return false; }
  }
  function currentMood() {
    var lm = mgr();
    var e = String((lm && lm.currentEmotion) || 'neutral').toLowerCase();
    e = MOOD_ALIAS[e] || e;
    return MOODS[e] ? e : 'neutral';
  }
  function speaking() {
    var lm = mgr();
    try { return !!(lm && lm.hasActiveLipSync && lm.hasActiveLipSync()); } catch (e) { return false; }
  }

  function step(dt, moodOverride) {
    var t = now();
    var m = moodOverride || currentMood();
    if (!moodOverride && m === 'neutral' && singing()) m = 'happy';
    if (m !== S.mood) {
      S.mood = m; S.moodSince = t;
      // 换情绪是「因」：惊讶/开心马上抖一下耳朵，尾巴先甩一大下
      if (m === 'surprised' || m === 'happy' || m === 'fear') { triggerEar('B', m === 'surprised' ? 1.6 : 1.1); }
      S.tailAmp += m === 'sad' ? 0 : 0.2;
    }
    var cfg = MOODS[S.mood];
    // 姿态平滑过渡（约 0.6s）
    var k = 1 - Math.exp(-dt / 0.6);
    var tgt = cfg.pose;
    // 惊讶的后仰是一下子的，3 秒内回落
    var surpriseFade = S.mood === 'surprised' ? Math.exp(-(t - S.moodSince) / 3) : 1;
    ['hx', 'hy', 'hz', 'bx', 'bz'].forEach(function (key) { S.pose[key] += (tgt[key] * surpriseFade - S.pose[key]) * k; });

    // 说话包络：语音越响点头越明显；音节起头（能量上升沿）给一个小的点头冲量
    var lm = mgr();
    var mv = (lm && Number(lm.mouthValue)) || 0;
    var spk = speaking();
    var env = spk ? mv : 0;
    S.speechEnv += (env - S.speechEnv) * (1 - Math.exp(-dt / 0.12));
    var rise = S.speechEnv - S.speechPrev; S.speechPrev = S.speechEnv;
    if (rise > 0.02) S.nodVel -= rise * 60;
    // 点头弹簧
    S.nodVel += (-S.nod * 90 - S.nodVel * 12) * dt;
    S.nod += S.nodVel * dt;

    // 尾巴：频率/幅度向情绪目标靠拢；说话时稍微兴奋一点
    var ta = cfg.tail[0] * (spk ? 1.2 : 1), tf = cfg.tail[1] * (spk ? 1.15 : 1);
    S.tailAmp += (ta - S.tailAmp) * (1 - Math.exp(-dt / 0.8));
    S.tailFreq += (tf - S.tailFreq) * (1 - Math.exp(-dt / 0.8));
    // 尾巴不是匀速摆：慢慢变化的「兴致」调制幅度，偶尔停一停
    S.tailPhase += TAU * S.tailFreq * dt * (0.75 + 0.25 * (1 + noise(t * 0.3, 7)));

    // 抖耳：按期望次数做泊松触发（每 0.1s 判一次），说话、刚换情绪更容易抖
    if (t >= S.nextEarCheck) {
      S.nextEarCheck = t + 0.1;
      var rate = cfg.ear[0] * (spk ? 1.6 : 1) * (t - S.moodSince < 4 ? 1.8 : 1);
      if (Math.random() < rate * 0.1) {
        var r = Math.random();
        triggerEar(r < 0.4 ? 'L' : r < 0.8 ? 'R' : 'B', cfg.ear[1] * (0.7 + Math.random() * 0.6));
      }
    }
    S.ears = S.ears.filter(function (e) { return t - e.t0 < 0.9; });
  }
  function triggerEar(side, amp) {
    S.ears.push({ t0: now(), amp: amp, side: side, f: 6 + Math.random() * 3 });
    S.stats.twitches++;
  }

  // 适配层通道 → 偏移写入（参数、量程、校准增益都由适配层决定；模型没有这个通道就跳过）
  function writeRef(core, ch, vRef) {
    var A = adapter();
    var r = A && A.refDelta ? A.refDelta(core, ch, vRef) : null;
    if (!r) return;
    writeOffset(core, { id: r.id, idx: r.idx, min: r.lo, max: r.hi }, r.d);
  }

  // 物理之前写的量要「换掉上一帧自己写的」，不能累加：宿主 saveParameters 在
  // afterMotionUpdate 之后拍快照、update 后 loadParameters 还原，我们的偏移会留到下一帧。
  function writeOffset(core, info, off) {
    if (!info) return;
    var cur = core.getParameterValueByIndex(info.idx);
    var a = S.applied[info.id];
    var base = (a && Math.abs(cur - a.left) < 1e-4) ? cur - a.off : cur;
    var v = clamp(base + off, info.min, info.max);
    core.setParameterValueByIndex(info.idx, v);
    S.applied[info.id] = { off: v - base, left: v };
  }

  // ---------------------------------------------------------------- 物理之前
  function prePhysics() {
    var core = S.core, rig = S.rig;
    if (!core || !rig) return;
    var t = now(), dt = clamp(t - S.last, 0, 0.1); S.last = t;
    S.stats.frames++;
    var why = yieldReason();
    S.stats.yield = why;
    if (why) { clearOffsets(core); return; }
    step(dt);
    var cfg = MOODS[S.mood];
    var bodyW = grooveActive() ? 0 : 1;   // 音乐律动在跑时身体交给律动
    var tt = (t - S.t0) * cfg.speed;
    var sw = cfg.sway * bodyW;
    // 数值一律是「参考模型单位」（头 ±30°、身 ±10°），由适配层换成这个模型的参数和量程
    var hw = bodyW || 0.4;
    writeRef(core, 'headX', (noise(tt, 1.3) * 4 + S.pose.hx) * hw);
    writeRef(core, 'headY', (noise(tt, 4.1) * 2.5 + S.pose.hy + S.nod * 6) * hw);
    writeRef(core, 'headZ', noise(tt * 0.8, 2.7) * 5 * sw + S.pose.hz * hw);
    writeRef(core, 'bodyX', noise(tt * 0.6, 9.2) * 3 * sw + S.pose.bx * bodyW);
    writeRef(core, 'bodyZ', noise(tt * 0.5, 5.5) * 2.5 * sw + S.pose.bz * bodyW);
    // 说话时嘴形在物理之前也写一份，模型自带的嘴部物理（笑/嘴X/嘴Y）才会跟着动；
    // 渲染前 mouthFinal 还会再写一次最终值（宿主会在中间按音量重写开合）
    var v = S.vis;
    if (v && S.lipW > 0.01) {
      try {
        var f = rig.mouth.form; if (f) core.setParameterValueByIndex(f.idx, clamp(mix(core.getParameterValueByIndex(f.idx), formValue(f, v.form), S.lipW * 0.7), f.min, f.max));
        var o = rig.mouth.open; if (o) core.setParameterValueByIndex(o.idx, clamp(o.min + (o.max - o.min) * v.open * S.lipW, o.min, o.max));
      } catch (e) { }
    }
  }
  function clearOffsets(core) {
    for (var id in S.applied) {
      var a = S.applied[id];
      try {
        var idx = core.getParameterIndex(id);
        var cur = core.getParameterValueByIndex(idx);
        if (Math.abs(cur - a.left) < 1e-4) core.setParameterValueByIndex(idx, cur - a.off);
      } catch (e) { }
    }
    S.applied = {};
  }
  function mix(a, b, w) { return a + (b - a) * w; }
  function formValue(info, f) { return f >= 0 ? info.def + (info.max - info.def) * f : info.def + (info.def - info.min) * f; }

  // ---------------------------------------------------------------- 物理之后
  function postPhysics() {
    var core = S.core, rig = S.rig;
    if (!core || !rig || S.stats.yield) return;
    applyAppendages(core, rig);
  }

  // 演唱舞台：舞台关掉了宿主的物理、自己按最终姿态再算一次，算完调这里叠耳朵/尾巴。
  // 舞台只交出附属件——全身姿态、口型、眨眼都是舞台按歌编排的，这里不碰。
  var lastStageT = 0;
  window.__nekoAliveStage = function (core, dt, mood) {
    if (off() || !core || core !== S.core || !S.rig) return;
    var t = now();
    if (t - lastStageT < 0.004) return;   // 同一帧只叠一次
    lastStageT = t;
    S.stats.stageFrames = (S.stats.stageFrames || 0) + 1;
    // 舞台上是在唱：尾巴比平时兴奋一档（按「说话」处理）
    step(clamp(dt || 1 / 30, 0, 0.1), MOODS[mood] ? mood : 'happy');
    applyAppendages(core, S.rig, 1.25);
  };

  function applyAppendages(core, rig, gain) {
    gain = gain || 1;
    var t = now();
    // 尾巴：沿链传播的波，越靠尾尖相位越晚、幅度越大；多条尾巴（狐仙）各错开一点
    rig.tail.forEach(function (o) {
      var phase = S.tailPhase - o.seg * 0.55 + (o.chain || 0) * 0.4;
      var add = Math.sin(phase) * S.tailAmp * gain * o.half * o.w;
      try { core.setParameterValueByIndex(o.idx, clamp(core.getParameterValueByIndex(o.idx) + add, o.min, o.max)); } catch (e) { }
    });
    // 耳朵：阻尼振荡；side 为空的输出（整体转动）两只耳朵抖都跟着动
    if (S.ears.length && rig.ear.length) {
      var sumBySide = { L: 0, R: 0, '': 0 };
      S.ears.forEach(function (e) {
        var dt = t - e.t0;
        var v = e.amp * Math.exp(-dt / 0.13) * Math.sin(TAU * e.f * dt);
        if (e.side !== 'R') sumBySide.L += v;
        if (e.side !== 'L') sumBySide.R += v;
        sumBySide[''] += v * 0.5;
      });
      rig.ear.forEach(function (o) {
        var s = sumBySide[o.side || ''];
        if (!s) return;
        try { core.setParameterValueByIndex(o.idx, clamp(core.getParameterValueByIndex(o.idx) + s * 0.45 * gain * o.half * o.w, o.min, o.max)); } catch (e) { }
      });
    }
  }

  // ---------------------------------------------------------------- 口型（渲染前最后一道）
  function updateVisemes(dt) {
    // 清唱：口型轨在跑，就直接用它（音节、声母闭唇、长音收尾都已经按干声算好）
    var Lp = window.__nekoMusicLips;
    if (Lp && Lp.active && typeof Lp.lastOpen === 'number' && isFinite(Lp.lastOpen)) {
      S.vis = { open: clamp(Lp.lastOpen, 0, 1), form: clamp(Number(Lp.lastForm) || 0, -1, 1), w: { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 } };
      S.lipW += (1 - S.lipW) * (1 - Math.exp(-dt / 0.05));
      return;
    }
    var spk = speaking();
    var an = window.globalAnalyser;
    if (spk && an && typeof window.FormantLipSyncAnalyzer === 'function') {
      if (!S.formant || S.formantSrc !== an) {
        try { S.formant = new window.FormantLipSyncAnalyzer(an); S.formantSrc = an; } catch (e) { S.formant = null; }
      }
    }
    var target = 0;
    if (spk && S.formant) {
      var w = S.formant.update(dt);
      var sum = w.aa + w.ih + w.ou + w.ee + w.oh;
      var open = 0, form = 0;
      if (sum > 0.001) {
        for (var k in VISEME) { open += VISEME[k][0] * w[k]; form += VISEME[k][1] * w[k]; }
        form /= sum;
        open = clamp(open / 0.7, 0, 1);
      }
      // 主程序的音量开合当兜底：共振峰没认出来但有声音时仍然张嘴
      var lm = mgr(); var mv = (lm && Number(lm.mouthValue)) || 0;
      open = Math.max(open, mv * 0.55);
      S.vis = { open: open, form: form, w: w };
      target = 1;
    }
    S.lipW += (target - S.lipW) * (1 - Math.exp(-dt / (target ? 0.05 : 0.15)));
    if (S.lipW < 0.01 && !spk) { S.vis = null; if (S.formant) { try { S.formant.reset(); } catch (e) { } } }
  }
  var lastMouthT = now();
  function mouthFinal(core) {
    if (!S.rig || core !== S.core) return;
    var t = now(), dt = t - lastMouthT;
    if (S.stats.yield) return;
    // 宿主在 update 前后各调一次覆盖：同一帧只分析一次
    if (dt > 0.004) { lastMouthT = t; updateVisemes(clamp(dt, 0, 0.1)); }
    var v = S.vis;
    if (!v || S.lipW < 0.01) return;
    var rig = S.rig;
    try {
      var o = rig.mouth.open;
      if (o) {
        var cur = core.getParameterValueByIndex(o.idx);
        core.setParameterValueByIndex(o.idx, clamp(mix(cur, o.min + (o.max - o.min) * v.open, S.lipW), o.min, o.max));
      }
      var f = rig.mouth.form;
      if (f) {
        var curF = core.getParameterValueByIndex(f.idx);
        // 表情原有嘴形保留一部分（开心时说话仍带笑）
        core.setParameterValueByIndex(f.idx, clamp(mix(curF, mix(curF, formValue(f, v.form), 0.7), S.lipW), f.min, f.max));
      }
      for (var k in rig.vowels) {
        var p = rig.vowels[k];
        core.setParameterValueByIndex(p.idx, clamp(p.min + (p.max - p.min) * (v.w[k] / 0.7) * S.lipW, p.min, p.max));
      }
    } catch (e) { }
  }

  // ---------------------------------------------------------------- 启动/诊断
  setInterval(bind, 500);
  bind();
  window.__nekoAlive = function () {
    var r = S.rig;
    return {
      rev: REV, bound: !!S.im, model: S.rigFor, mood: S.mood, yield: S.stats.yield, frames: S.stats.frames,
      twitches: S.stats.twitches, stageFrames: S.stats.stageFrames || 0, tail: r ? r.tail.length + ' ' + (r.groups.tail || []).join('/') : null,
      ears: r ? r.ear.length + ' L' + r.ear.filter(function (x) { return x.side === 'L'; }).length
        + ' R' + r.ear.filter(function (x) { return x.side === 'R'; }).length + ' ' + (r.groups.ear || []).join('/') : null,
      adapter: (adapter() && adapter().REV) || null,
      tailAmp: +S.tailAmp.toFixed(2), tailFreq: +S.tailFreq.toFixed(2), lipW: +S.lipW.toFixed(2),
      vis: S.vis ? { open: +S.vis.open.toFixed(2), form: +S.vis.form.toFixed(2) } : null,
      vowels: r ? Object.keys(r.vowels) : null
    };
  };
  window.__nekoAliveTwitch = function (side) { triggerEar(side || 'B', 1.4); };
})();
