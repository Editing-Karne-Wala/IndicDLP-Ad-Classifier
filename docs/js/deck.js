(() => {
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const stage = $('#stage');
  const slides = $$('.slide');
  let cur = 0, step = 0, lang = 'en';
  let inspTok = 0, ocrTok = 0, tourOn = true, pinned = false;

  // Responsive 1920x1080 fit
  function fit() {
    const s = Math.min(innerWidth / 1920, innerHeight / 1080);
    stage.style.transform = `scale(${s * 0.985})`;
  }
  addEventListener('resize', fit);
  fit();

  // Count-up stat numbers
  function countUp(el) {
    const raw = parseFloat(el.dataset.count);
    if (isNaN(raw)) return;
    const dec = +(el.dataset.dec || 0);
    const suf = el.dataset.suffix || '';
    const pre = el.dataset.prefix || '';
    const isInt = el.dataset.fmt === 'int';
    const t0 = performance.now() + 180;
    const D = 1200;
    (function frame(now) {
      if (!slides[cur].contains(el)) return;
      const p = Math.max(0, Math.min(1, (now - t0) / D));
      const e = 1 - Math.pow(1 - p, 4);
      const val = raw * e;
      el.textContent = pre + (isInt ? Math.round(val).toLocaleString('en-US') : val.toFixed(dec)) + suf;
      if (p < 1) requestAnimationFrame(frame);
    })(performance.now());
  }

  function animateBars(sl) {
    sl.querySelectorAll('.hbar .fill').forEach((f, idx) => {
      f.style.width = '0%';
      setTimeout(() => { f.style.width = (f.dataset.w || 0) + '%'; }, 240 + idx * 90);
    });
  }

  function stepsOf(i) {
    return [...slides[i].querySelectorAll('.frag')].sort((a, b) => (+a.dataset.step || 1) - (+b.dataset.step || 1));
  }
  function maxStep(i) {
    return stepsOf(i).reduce((m, e) => Math.max(m, +e.dataset.step || 1), 0);
  }

  function applyStep(n) {
    step = n;
    stepsOf(cur).forEach(el => {
      const s = +el.dataset.step || 1;
      el.classList.toggle('on', s <= step);
    });
  }

  function show(i, s, dir = 1) {
    inspTok++; ocrTok++;
    i = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((sl, k) => {
      sl.classList.remove('active', 'prev');
      if (k === i) sl.classList.add('active');
      else if (k < i || (k === cur && dir > 0)) sl.classList.add('prev');
    });
    cur = i;
    const targetStep = (s === undefined) ? maxStep(i) : s;
    applyStep(targetStep);
    $('#tb-cnt').textContent = `${cur + 1} / ${slides.length}`;
    $('#progress').style.width = `${((cur + 1) / slides.length) * 100}%`;
    location.hash = '#' + (cur + 1);

    const activeSlide = slides[cur];
    activeSlide.querySelectorAll('[data-count]').forEach(countUp);
    animateBars(activeSlide);
    updateOverviewActive();
    updateDrawerContent();
    if (activeSlide.id === 's9') initInspector();
    if (activeSlide.id === 's14') initOcrStudio();
  }

  function next() {
    const mx = maxStep(cur);
    if (step < mx) applyStep(step + 1);
    else if (cur < slides.length - 1) show(cur + 1, maxStep(cur + 1), 1);
  }
  function prev() {
    if (cur > 0) show(cur - 1, maxStep(cur - 1), -1);
  }
  function replay() {
    const sl = slides[cur];
    sl.classList.remove('active');
    void sl.offsetWidth;
    sl.classList.add('active');
    applyStep(0);
    let s = 1;
    const mx = maxStep(cur);
    const iv = setInterval(() => {
      if (s > mx || !sl.classList.contains('active')) { clearInterval(iv); return; }
      applyStep(s++);
    }, 260);
    sl.querySelectorAll('[data-count]').forEach(countUp);
    animateBars(sl);
    if (sl.id === 's9') initInspector();
    if (sl.id === 's14') initOcrStudio();
  }

  // Bilingual EN / বাংলা translation toggle
  function setLang(l) {
    lang = l;
    $$('[data-en][data-bn]').forEach(el => {
      el.innerHTML = el.dataset[lang] || el.dataset.en;
      if (lang === 'bn') el.classList.add('bn');
      else el.classList.remove('bn');
    });
    const btn = $('#btn-lang');
    btn.textContent = lang === 'en' ? 'বাংলা / EN' : 'EN / বাংলা';
    buildOverview();
    if (slides[cur].id === 's14') renderOcrCard(curOcrIdx, false);
  }
  $('#btn-lang').onclick = () => setLang(lang === 'en' ? 'bn' : 'en');

  // Interactive Slide 5: Letterbox vs Stretch demo
  window.setCropMode = (mode) => {
    $$('#lbx-mode-btns button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
    const sq1 = $('#lbx-sq-wide'), sq2 = $('#lbx-sq-tall');
    const note = $('#lbx-status');
    if (!sq1 || !sq2) return;
    if (mode === 'stretch') {
      sq1.className = 'lbx-square bad stretch';
      sq2.className = 'lbx-square bad stretch';
      note.innerHTML = '<b style="color:var(--rose)">Aspect Warping ON:</b> Bengali <i>matra</i> bars & vertical column strokes are heavily compressed or sheared inside 224×224!';
    } else {
      sq1.className = 'lbx-square pad';
      sq2.className = 'lbx-square pad';
      note.innerHTML = '<b style="color:var(--emerald)">Aspect-Preserving Letterbox ON:</b> Bicubic thumbnail + white symmetric pad (fill=255) keeps stroke proportions intact!';
    }
  };

  // Interactive Slide 8: Threshold Gate Simulator
  window.setGatePreset = (tau) => {
    $$('#gate-presets button').forEach(b => b.classList.toggle('active', b.dataset.tau === String(tau)));
    const out = $('#gate-sim-out');
    if (!out) return;
    const map = {
      '0.50': ['Raw Argmax (p ≥ 0.50)', 'Many bordered bulletins & skinny news columns still leak into Ad predictions without geometric validation.', 'Higher Recall, High News FP'],
      '0.70': ['Headline Base Gate (p ≥ 0.70)', 'Standard crop classification floor tuned on the 6,803-crop Evaluation split before structural shields.', 'Balanced Base Gate'],
      '0.85': ['Production Default (0.70 base + 0.85/0.88 Shields)', 'Portraits require char_count ≥ 10 & p ≥ 0.85; boxed paragraphs require p ≥ 0.88; masthead & tall columns locked safe.', 'Verified: 367 Ads · 2,247 News Protected']
    };
    const [t, d, b] = map[String(tau)];
    out.innerHTML = `<div style="font:700 17px var(--mono);color:var(--cobalt);margin-bottom:4px">${t}</div><div style="font-size:17px;color:var(--ink2);line-height:1.38">${d}</div><div style="margin-top:8px;display:inline-block;padding:4px 12px;border-radius:8px;background:var(--mint);color:var(--emerald);font:600 13px var(--mono)">${b}</div>`;
  };

  // Slide 9: Interactive Broadsheet Zoom & Gating Inspector
  let curPageKey = 'p001_test', showAds = true, showNews = true, confThr = 0.70, Z = 1.45, cx = 920, cy = 1150;
  window.switchInspPage = (key) => {
    curPageKey = key;
    $$('#insp-page-btns button').forEach(b => b.classList.toggle('active', b.dataset.pg === key));
    cx = key === 'p001_test' ? 1420 : 900;
    cy = key === 'p001_test' ? 1400 : 1200;
    initInspector(true);
  };

  function initInspector(keepTok) {
    if (!window.DECK_DATA) return;
    const my = keepTok ? inspTok : ++inspTok;
    const W = 1714, H = 2420, TH_W = 516, TH_H = 728;
    const data = window.DECK_DATA[curPageKey];
    const ed64 = curPageKey === 'p001_test' ? (window.DECK_DATA.p1_editorial_64 || []) : [];
    const imgSrc = curPageKey === 'p001_test' ? 'assets/img/raw_p001.jpg' : 'assets/img/raw_p005.jpg';

    const pg = $('#insp-page');
    const canvas = $('#insp-canvas');
    const vp = $('#insp-vp');
    if (!pg || !canvas || !vp) return;

    function buildBoxes(host, isThumb) {
      let html = `<img src="${imgSrc}" alt="1946 scan">`;
      if (isThumb) html += '<div id="insp-lens"></div>';
      const sx = isThumb ? TH_W / W : 1, sy = isThumb ? TH_H / H : 1;
      if (showNews && ed64.length) {
        ed64.forEach((r, idx) => {
          const x = (r.x / 100) * W * sx, y = (r.y / 100) * H * sy, w = (r.w / 100) * W * sx, h = (r.h / 100) * H * sy;
          html += `<div class="det-box news" data-kind="news" data-idx="${idx}" style="--eb:#059669;left:${x}px;top:${y}px;width:${w}px;height:${h}px"></div>`;
        });
      }
      if (showAds && data && data.ads) {
        data.ads.forEach((a, idx) => {
          if (a.ad_probability < confThr) return;
          const [x1, y1, x2, y2] = a.box;
          html += `<div class="det-box" data-kind="ad" data-idx="${idx}" style="--eb:#e11d48;left:${x1 * sx}px;top:${y1 * sy}px;width:${(x2 - x1) * sx}px;height:${(y2 - y1) * sy}px"></div>`;
        });
      }
      host.innerHTML = html;
    }
    buildBoxes(pg, true);
    buildBoxes(canvas, false);

    const adsVis = (data.ads || []).filter(a => a.ad_probability >= confThr);
    $('#insp-count').textContent = `${adsVis.length} Ads (τ≥${confThr.toFixed(2)}) · ${data.protected_news} News Safe`;

    function renderLens() {
      const vw = vp.clientWidth || 1080, vh = vp.clientHeight || 580;
      const hw = vw / Z / 2, hh = vh / Z / 2;
      cx = Math.max(hw, Math.min(W - hw, cx));
      cy = Math.max(hh, Math.min(H - hh, cy));
      canvas.style.transform = `translate(${vw / 2 - cx * Z}px,${vh / 2 - cy * Z}px) scale(${Z})`;
      const lens = $('#insp-lens');
      if (lens) {
        const sc = TH_W / W;
        lens.style.left = (cx - hw) * sc + 'px';
        lens.style.top = (cy - hh) * sc + 'px';
        lens.style.width = (2 * hw * sc) + 'px';
        lens.style.height = (2 * hh * sc) + 'px';
      }
      // Hit-test smallest box under cursor
      let best = null, bestA = 1e12;
      adsVis.forEach((a, i) => {
        const [x1, y1, x2, y2] = a.box;
        if (cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2) {
          const area = (x2 - x1) * (y2 - y1);
          if (area < bestA) { bestA = area; best = { kind: 'ad', obj: a, i }; }
        }
      });
      if (!best && showNews && ed64.length) {
        ed64.forEach((r, i) => {
          const x1 = r.x / 100 * W, y1 = r.y / 100 * H, x2 = (r.x + r.w) / 100 * W, y2 = (r.y + r.h) / 100 * H;
          if (cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2) {
            const area = (x2 - x1) * (y2 - y1);
            if (area < bestA) { bestA = area; best = { kind: 'news', obj: r, i }; }
          }
        });
      }
      const ro = $('#insp-readout');
      if (ro) {
        if (best && best.kind === 'ad') {
          const a = best.obj;
          ro.style.borderLeftColor = 'var(--rose)';
          ro.innerHTML = `<b>Verified Ad (#${best.i + 1})</b> · p = <b style="color:var(--rose)">${a.ad_probability.toFixed(4)}</b> · Size ${a.bw}×${a.bh} px · Margin γ=${a.gamma.toFixed(2)} · Otsu H=${a.shannon_H.toFixed(2)} · ${a.char_count} chars`;
        } else if (best && best.kind === 'news') {
          const r = best.obj;
          ro.style.borderLeftColor = 'var(--emerald)';
          const snippet = (r.text || '').replace(/\n/g, ' ').slice(0, 68);
          ro.innerHTML = `<b style="color:var(--emerald)">Protected Editorial (${r.label})</b> · "${snippet || 'Archival Editorial Text'}..."`;
        } else {
          ro.style.borderLeftColor = 'var(--cobalt)';
          ro.innerHTML = pinned ? '<b>Lens Pinned</b>, click the scan again to release · Drag threshold slider to test gating.' : `Move cursor over <b>${curPageKey === 'p001_test' ? 'Page 1' : 'Page 5'}</b> or click to pin lens (Zoom ×${Z.toFixed(2)}).`;
        }
      }
    }

    pg.onmousemove = e => {
      tourOn = false;
      if (pinned) return;
      const r = pg.getBoundingClientRect();
      cx = ((e.clientX - r.left) / r.width) * W;
      cy = ((e.clientY - r.top) / r.height) * H;
      renderLens();
    };
    pg.onclick = e => { e.stopPropagation(); pinned = !pinned; renderLens(); };
    $('#insp-zoom').oninput = e => { Z = +e.target.value; $('#insp-zv').textContent = '×' + Z.toFixed(1); renderLens(); };
    $('#insp-thr').oninput = e => { confThr = +e.target.value; $('#insp-tv').textContent = confThr.toFixed(2); initInspector(true); };
    $('#tog-ads').onclick = () => { showAds = !showAds; $('#tog-ads').classList.toggle('active', showAds); initInspector(true); };
    $('#tog-news').onclick = () => { showNews = !showNews; $('#tog-news').classList.toggle('active', showNews); initInspector(true); };
    $('#tog-tour').onclick = () => { tourOn = !tourOn; pinned = false; $('#tog-tour').classList.toggle('active', tourOn); };

    const waypoints = curPageKey === 'p001_test'
      ? [[1430, 1400], [580, 340], [1420, 2100], [720, 920]]
      : [[1420, 1160], [600, 1500], [1150, 720], [500, 2100]];
    let wpIdx = 0, t0 = performance.now();
    function tickTour(now) {
      if (my !== inspTok) return;
      if (tourOn && !pinned) {
        const u = (now - t0) / 3400;
        if (u >= 1) { wpIdx = (wpIdx + 1) % waypoints.length; t0 = now; }
        else {
          const a = waypoints[wpIdx], b = waypoints[(wpIdx + 1) % waypoints.length];
          const ease = u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
          cx = a[0] + (b[0] - a[0]) * ease;
          cy = a[1] + (b[1] - a[1]) * ease;
          renderLens();
        }
      }
      requestAnimationFrame(tickTour);
    }
    renderLens();
    requestAnimationFrame(tickTour);
  }

  // Slide 10: Interactive Bengali OCR Studio
  let curOcrIdx = 0;
  function initOcrStudio() {
    if (!window.DECK_DATA || !window.DECK_DATA.p1_ocr_tour) return;
    const spots = window.DECK_DATA.p1_ocr_tour;
    const pg = $('#ocr-page');
    if (!pg) return;
    pg.innerHTML = `<img src="assets/img/raw_p001.jpg" alt="Jugantar Jan 1 1946">` + spots.map((s, i) => `
      <div class="ocr-hs ${i === curOcrIdx ? 'active' : ''}" data-oi="${i}" style="left:${s.x}%;top:${s.y}%;width:${s.w}%;height:${s.h}%">
        <span class="badge">${i + 1}</span>
      </div>`).join('');
    $$('#ocr-page .ocr-hs').forEach(el => {
      el.onclick = e => { e.stopPropagation(); renderOcrCard(+el.dataset.oi, true); };
    });
    renderOcrCard(curOcrIdx, true);
  }

  function renderOcrCard(idx, animate) {
    if (!window.DECK_DATA) return;
    const spots = window.DECK_DATA.p1_ocr_tour;
    curOcrIdx = idx;
    $$('#ocr-page .ocr-hs').forEach((el, k) => el.classList.toggle('active', k === idx));
    const s = spots[idx];
    const crop = $('#ocr-crop-img');
    const laser = $('#ocr-laser');
    const bnEl = $('#ocr-bn-out'), enEl = $('#ocr-en-out'), lblEl = $('#ocr-lbl');
    if (!crop || !bnEl) return;

    lblEl.textContent = `${s.label} · Region #${idx + 1} of 65`;
    // Zoom background image to match region
    const W = 1714, H = 2420;
    const rw = s.w / 100 * W, rh = s.h / 100 * H;
    const cw = 900, ch = 185;
    const sc = Math.min(cw / rw, ch / rh, 1.35) * 0.92;
    const bw = W * sc, bh = H * sc;
    const ox = (cw - rw * sc) / 2 - (s.x / 100 * W * sc);
    const oy = (ch - rh * sc) / 2 - (s.y / 100 * H * sc);
    crop.style.backgroundImage = "url('assets/img/raw_p001.jpg')";
    crop.style.backgroundSize = `${bw}px ${bh}px`;
    crop.style.backgroundPosition = `${ox}px ${oy}px`;

    const my = ++ocrTok;
    if (!animate) {
      bnEl.textContent = s.bn;
      enEl.textContent = s.en;
      return;
    }
    laser.classList.remove('run');
    void laser.offsetWidth;
    laser.classList.add('run');
    bnEl.textContent = '';
    enEl.textContent = 'Decoding Bengali glyphs...';
    const chars = [...s.bn];
    let k = 0;
    (function typeBn() {
      if (my !== ocrTok) return;
      bnEl.textContent = chars.slice(0, k).join('');
      k++;
      if (k <= chars.length) setTimeout(typeBn, 22);
      else enEl.textContent = s.en;
    })();
  }
  window.nextOcrRegion = () => {
    const n = (window.DECK_DATA && window.DECK_DATA.p1_ocr_tour.length) || 4;
    renderOcrCard((curOcrIdx + 1) % n, true);
  };

  // Overview grid + Notes / Evidence drawer
  function buildOverview() {
    const g = $('#ov-grid');
    if (!g) return;
    g.innerHTML = slides.map((s, i) => {
      const h = s.querySelector('h1,h2');
      const title = h ? h.textContent.trim().slice(0, 64) : (s.dataset.title || `Slide ${i + 1}`);
      return `<button class="ov-item ${i === cur ? 'cur' : ''}" data-go="${i}"><b>${String(i + 1).padStart(2, '0')}</b><span>${title}</span></button>`;
    }).join('');
    $$('.ov-item').forEach(b => b.onclick = () => { $('#ov-overlay').classList.remove('show'); show(+b.dataset.go); });
  }
  function updateOverviewActive() {
    $$('.ov-item').forEach((b, k) => b.classList.toggle('cur', k === cur));
  }

  let drawerMode = null;
  function updateDrawerContent() {
    const dr = $('#drawer');
    if (!drawerMode) { dr.classList.remove('show'); return; }
    const sl = slides[cur];
    const src = sl.querySelector(drawerMode === 'notes' ? '.notes' : '.evidence');
    $('#drawer-title').textContent = drawerMode === 'notes' ? `Speaker Notes · Slide ${cur + 1}` : `Verified Sources · Slide ${cur + 1}`;
    $('#drawer-body').innerHTML = src ? src.innerHTML : '<p>No entries attached for this slide.</p>';
    dr.classList.add('show');
  }
  function toggleDrawer(mode) {
    drawerMode = drawerMode === mode ? null : mode;
    $('#btn-notes').classList.toggle('on', drawerMode === 'notes');
    $('#btn-ev').classList.toggle('on', drawerMode === 'evidence');
    updateDrawerContent();
  }

  // Laser cursor
  let laserOn = false;
  function toggleLaser() {
    laserOn = !laserOn;
    $('#btn-laser').classList.toggle('on', laserOn);
    $('#laser').style.display = laserOn ? 'block' : 'none';
    document.body.style.cursor = laserOn ? 'none' : '';
  }
  addEventListener('mousemove', e => {
    if (!laserOn) return;
    const l = $('#laser');
    l.style.left = e.clientX + 'px';
    l.style.top = e.clientY + 'px';
  });

  // HUD wiring
  $('#btn-prev').onclick = prev;
  $('#btn-next').onclick = next;
  $('#btn-replay').onclick = replay;
  $('#btn-laser').onclick = toggleLaser;
  $('#btn-ov').onclick = () => { buildOverview(); $('#ov-overlay').classList.toggle('show'); };
  $('#btn-notes').onclick = () => toggleDrawer('notes');
  $('#btn-ev').onclick = () => toggleDrawer('evidence');
  $('#btn-fs').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {});
  $('#ov-close').onclick = () => $('#ov-overlay').classList.remove('show');

  addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT') return;
    const k = e.key;
    if (k === 'ArrowRight' || k === ' ' || k === 'PageDown') { e.preventDefault(); next(); }
    else if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev(); }
    else if (k === 'Home') show(0);
    else if (k === 'End') show(slides.length - 1);
    else if (k === 'r' || k === 'R') replay();
    else if (k === 'l' || k === 'L') toggleLaser();
    else if (k === 'b' || k === 'B') setLang(lang === 'en' ? 'bn' : 'en');
    else if (k === 'o' || k === 'O') { buildOverview(); $('#ov-overlay').classList.toggle('show'); }
    else if (k === 'n' || k === 'N') toggleDrawer('notes');
    else if (k === 'v' || k === 'V') toggleDrawer('evidence');
    else if (k === 'f' || k === 'F') $('#btn-fs').click();
    else if (k === 'Escape') { $('#ov-overlay').classList.remove('show'); if (drawerMode) toggleDrawer(drawerMode); }
  });

  // Init
  addEventListener('hashchange', () => {
    const h = Math.max(0, Math.min(slides.length - 1, (+location.hash.slice(1) || 1) - 1));
    if (h !== cur) show(h, maxStep(h), h > cur ? 1 : -1);
  });
  buildOverview();
  const startIdx = Math.max(0, Math.min(slides.length - 1, (+location.hash.slice(1) || 1) - 1));
  show(startIdx, maxStep(startIdx), 1);
})();
