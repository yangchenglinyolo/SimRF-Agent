/* Canvas views of the branchline Geometry IR and the registered HFSS Touchstone data. */
(() => {
  "use strict";

  const colors = Object.freeze({ S11: "#127d73", S21: "#cd782e", S31: "#8269af", S41: "#4b81bd" });
  const keys = Object.keys(colors);
  const mono = '"IBM Plex Mono", Consolas, monospace';
  const ui = '"Segoe UI", "Microsoft YaHei", sans-serif';
  const canvases = new WeakMap();
  let surfaceGrain;

  function laminateTexture(c) {
    if (!surfaceGrain) {
      const texture = document.createElement("canvas");
      texture.width = texture.height = 64;
      const t = texture.getContext("2d"), pixels = t.createImageData(64, 64);
      let seed = 2719;
      for (let i = 0; i < pixels.data.length; i += 4) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = seed & 1 ? 255 : 0;
        pixels.data[i + 3] = (seed >>> 27) / 3;
      }
      t.putImageData(pixels, 0, 0);
      surfaceGrain = texture;
    }
    return c.createPattern(surfaceGrain, "repeat");
  }

  function surface(canvas, paint) {
    if (!canvas || !canvas.getContext) return null;
    let state = canvases.get(canvas);
    if (!state) {
      state = { hover: null };
      canvases.set(canvas, state);
      state.draw = () => {
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        if (width < 8 || height < 8) return;
        const ratio = Math.min(window.devicePixelRatio || 1, 3);
        const w = Math.round(width * ratio), h = Math.round(height * ratio);
        if (canvas.width !== w) canvas.width = w;
        if (canvas.height !== h) canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
        ctx.clearRect(0, 0, width, height);
        ctx.save();
        state.paint(ctx, width, height, state);
        ctx.restore();
      };
      state.observer = new ResizeObserver(state.draw);
      state.observer.observe(canvas);
    }
    state.paint = paint;
    state.draw();
    return state;
  }

  function poly(c, points, color, line) {
    c.beginPath();
    points.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y));
    c.closePath();
    if (color) { c.fillStyle = color; c.fill(); }
    if (line) { c.strokeStyle = line; c.lineWidth = 0.8; c.stroke(); }
  }

  function stroke(c, points, color, width = 1) {
    c.beginPath();
    points.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y));
    c.lineWidth = width;
    c.strokeStyle = color;
    c.stroke();
  }

  function label(c, text, x, y, options = {}) {
    c.fillStyle = options.color || "#48645d";
    c.font = (options.weight || "400") + " " + (options.size || 10) + "px " + (options.font || mono);
    c.textAlign = options.align || "left";
    c.textBaseline = "middle";
    c.fillText(text, x, y);
  }

  function disk(c, x, y, radius, fill) {
    c.beginPath(); c.arc(x, y, radius, 0, Math.PI * 2);
    c.fillStyle = fill; c.fill();
  }

  function geometry(canvas, geom, options = {}) {
    if (canvas) canvas.setAttribute("aria-label", "根据几何参数绘制的分支线电桥和四个端口");
    return surface(canvas, (c, width, height) => {
      const bg = c.createLinearGradient(0, 0, width, height);
      bg.addColorStop(0, "#f1f7f2"); bg.addColorStop(1, "#e4efe8");
      c.fillStyle = bg; c.fillRect(0, 0, width, height);
      c.fillStyle = "#a6bdb06b";
      for (let x = 8; x < width; x += 12) {
        for (let y = 8; y < height; y += 12) c.fillRect(x, y, 1.05, 1.05);
      }

      const p = geom && geom.parameters;
      if (!p || geom.topology !== "single_section_microstrip_branchline" ||
          ![p.series_width_mm, p.shunt_width_mm, p.arm_length_mm, p.feed_width_mm, p.feed_length_mm,
            geom.substrate?.thickness_mm, geom.substrate?.copper_thickness_mm]
            .every(n => Number.isFinite(n) && n > 0)) {
        label(c, "缺少可绘制的几何数据", width / 2, height / 2, { align: "center", size: 12, font: ui });
        return;
      }
      const l = p.arm_length_mm, d = p.feed_length_mm, w = p.series_width_mm;
      const s = p.shunt_width_mm, f = p.feed_width_mm;
      const sub = geom.substrate.thickness_mm, cu = geom.substrate.copper_thickness_mm;
      // Same board extents and strip boxes as rf_agent.builder._build_geometry().
      const left = -d, right = l + d, front = -12, back = l + 12;
      const top = options.view === "top";
      const axes = top ? [[1, 0], [0, -1], [0, 0]] : [[0.89, 0.43], [0.83, -0.44], [0, -1.02]];
      const project = (x, y, z) => [
        (x - l / 2) * axes[0][0] + (y - l / 2) * axes[1][0],
        (x - l / 2) * axes[0][1] + (y - l / 2) * axes[1][1] + z * axes[2][1]
      ];
      const board = [[left, front], [right, front], [right, back], [left, back]];
      const corners = board.map(([x, y]) => project(x, y, 0));
      const span = j => Math.max(...corners.map(q => q[j])) - Math.min(...corners.map(q => q[j]));
      const marginX = width < 350 ? 24 : 35;
      const marginY = top ? 18 : Math.min(28, height * 0.115);
      const scale = Math.min((width - marginX * 2) / span(0), (height - 2 * marginY) / (span(1) + sub));
      const point = (x, y, z = 0) => {
        const q = project(x, y, z);
        return [width / 2 + q[0] * scale, (height - (top ? 0 : sub * scale)) / 2 + q[1] * scale];
      };
      const face = z => board.map(([x, y]) => point(x, y, z));

      c.save();
      c.shadowColor = "rgba(26,65,47,.27)";
      c.shadowBlur = Math.max(6, scale * 2);
      c.shadowOffsetY = scale * 1.6;
      poly(c, face(-sub-cu), "#416754");
      c.restore();
      if (!top) {
        for (const edge of [0, 1]) {
          const a = board[edge], b = board[edge + 1];
          const side = (z1, z2) => [point(...a, z1), point(...b, z1), point(...b, z2), point(...a, z2)];
          poly(c, side(-sub, -sub-cu), "#af8149", "#ab8658");
          poly(c, side(0, -sub), edge ? "#284f44" : "#315747");
        }
      }
      const finish = c.createLinearGradient(width * 0.25, 0, width * 0.72, height);
      finish.addColorStop(0, "#427c66"); finish.addColorStop(0.48, "#386d59"); finish.addColorStop(1, "#2c614f");
      poly(c, face(0), finish, "#476f5b");
      poly(c, face(0), laminateTexture(c));
      const copper = c.createLinearGradient(width * 0.24, height * 0.72, width * 0.74, height * 0.2);
      copper.addColorStop(0, "#d6a85e"); copper.addColorStop(0.31, "#f2d58d");
      copper.addColorStop(0.7, "#e3bb70"); copper.addColorStop(1, "#f2d38b");
      const strips = [
        [0, -w / 2, l, w], [0, l - w / 2, l, w], [-s / 2, 0, s, l], [l - s / 2, 0, s, l],
        [left, -f / 2, d, f], [l, -f / 2, d, f], [l, l-f/2, d, f], [left, l-f/2, d, f]
      ];
      c.beginPath();
      for (const [x, y, dx, dy] of strips) {
        [[x,y],[x+dx,y],[x+dx,y+dy],[x,y+dy]].forEach(([px, py], i) => {
          const [sx, sy] = point(px, py, cu);
          if (i) c.lineTo(sx, sy); else c.moveTo(sx, sy);
        });
        c.closePath();
      }
      c.save();
      c.shadowColor = "rgba(45,40,15,.3)"; c.shadowBlur = 1.6; c.shadowOffsetY = 1;
      c.fillStyle = copper; c.fill();
      c.restore();

      const ports = [[left,0,-1],[right,0,1],[right,l,1],[left,l,-1]];
      ports.forEach(([x, y, dir], i) => {
        const [px, py] = point(x,y,cu);
        const dx = top ? 11 : 13;
        const dy = top ? 0 : dir * 5;
        const tx = Math.max(13, Math.min(width - 13, px + dir * (dx + 16)));
        stroke(c, [[px,py], [px + dir * dx, py + dy], [tx - dir * 7, py + dy]], "#688073", 1);
        disk(c, px, py, 2.15, "#f8e4a9");
        label(c, "P" + (i+1), tx, py + dy, { size: 10.5, weight: 600, align: "center", color: "#285040" });
      });
      // Axes are projected from the same basis as the board. The scale follows its X axis.
      if (width > 210 && height > 100) {
        const ox = 20, oy = height - 16;
        [["X", axes[0]], ["Y", axes[1]]].forEach(([name, v]) => {
          const m = Math.hypot(...v), dx = v[0]/m, dy = v[1]/m;
          stroke(c, [[ox,oy],[ox+12*dx,oy+12*dy]], "#719184");
          label(c, name, ox+19*dx, oy+18*dy, { size: 8, align:"center", color: "#637d70" });
        });
        disk(c, ox, oy, 1.7, "#628575");
        const bar = 5 * scale * Math.hypot(...axes[0]), end = width - 17;
        stroke(c, [[end - bar,height-15],[end-bar,height-12],[end,height-12],[end,height-15]], "#768c80");
        label(c, "5 mm", end-bar/2, height-21, { size: 9, align: "center" });
      }
    });
  }

  function spacing(raw) {
    const base = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 5, 10].find(n => n * base >= raw - base * 1e-8) * base;
  }

  function sparameters(canvas, data, options = {}) {
    if (!canvas) return;
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "HFSS 导出的 S 参数曲线，可以使用左右方向键查看扫频数据");
    const frequencies = data?.frequencies_ghz || [];
    const series = data?.series || {};
    const visible = keys.filter(k => (options.visible || keys).includes(k) && series[k]?.length === frequencies.length);
    const samples = visible.flatMap(k => series[k].filter(Number.isFinite));
    const state = surface(canvas, (c, width, height, st) => {
      st.track = null;
      if (!samples.length || frequencies.length < 2) {
        label(c, visible.length ? "暂无已验证的曲线数据" : "请选择一条 S 参数曲线", width / 2, height / 2,
          { size: 12, align: "center", font: ui });
        return;
      }
      const l = width < 300 ? 34 : 42, r = width - 13, t = 23, b = height - 30;
      if (r <= l || b <= t) return;
      const minF = frequencies[0], maxF = frequencies.at(-1);
      if (!(maxF > minF)) return;
      const minDB = samples.reduce((a,n) => Math.min(a,n), Infinity);
      const maxDB = samples.reduce((a,n) => Math.max(a,n), 0);
      const step = spacing(Math.max(5, maxDB-minDB) / (height > 180 ? 5 : 4));
      const low = Math.min(Math.floor(minDB/step)*step, maxDB-step), high = Math.ceil(maxDB/step)*step;
      const sx = f => l + (f-minF)/(maxF-minF)*(r-l);
      const sy = v => b - (v-low)/(high-low)*(b-t);
      label(c, "dB", l, 10, { size: 9.5, color: "#74847d" });
      for (let y = low; y <= high + step/100; y += step) {
        const yPos = sy(y);
        c.setLineDash([3, 4]);
        stroke(c, [[l,yPos],[r,yPos]], "#dce6e0");
        c.setLineDash([]);
        label(c, String(Number(y.toFixed(2))), l-8, yPos, { size: 9.5, align:"right" });
      }
      const intervals = Math.max(1, Math.min(8, Math.floor((r-l)/66)));
      const xStep = spacing((maxF-minF)/intervals);
      const decimals = Math.max(1, Math.min(5, -Math.floor(Math.log10(xStep))));
      const tickLabel = f => {
        let digits = decimals;
        while (digits < 5 && Math.abs(f - Number(f.toFixed(digits))) > 1e-8) digits++;
        return f.toFixed(digits);
      };
      const ticks = [minF];
      for (let x = minF + xStep; x < maxF - 1e-9; x += xStep) {
        if (r - sx(x) >= 34) ticks.push(x);
      }
      ticks.push(maxF);
      ticks.forEach(f => {
        const x = sx(f);
        stroke(c, [[x,b],[x,b+3]], "#b3c4b9");
        label(c, tickLabel(f), x, b+13, { size: 9.5, align: "center" });
      });
      label(c, "GHz", (l+r)/2, height-3.5, {size: 9, align:"center", color:"#74847d"});
      c.save();
      c.beginPath(); c.rect(l,t-1,r-l,b-t+2); c.clip();
      visible.forEach(k => {
        c.strokeStyle = colors[k];
        c.lineWidth = 2;
        c.lineJoin = "round";
        c.lineCap = "round";
        // Near-equal coupling curves can overlap. Separate S31 with a dashed stroke.
        c.setLineDash(k === "S31" ? [5,3] : []);
        c.beginPath();
        let connected = false;
        series[k].forEach((value, i) => {
          if (!Number.isFinite(value)) { connected = false; return; }
          if (connected) c.lineTo(sx(frequencies[i]), sy(value));
          else c.moveTo(sx(frequencies[i]), sy(value));
          connected = true;
        });
        c.stroke();
      });
      c.restore();
      st.track = {l,r,t,b,frequencies};
      const i = st.hover;
      if (i === null || i >= frequencies.length) return;
      const x = sx(frequencies[i]);
      c.setLineDash([3,3]); stroke(c, [[x,t],[x,b]], "#729184"); c.setLineDash([]);
      const values = visible.filter(k => Number.isFinite(series[k][i]));
      values.forEach(k => {
        disk(c, x, sy(series[k][i]), 3.8, "white"); disk(c, x, sy(series[k][i]), 2.5, colors[k]);
      });
      const floatWidth = 127, floatHeight = 26 + values.length * 17;
      const fx = Math.max(1, Math.min(width-floatWidth-1, x+floatWidth+12 <= width ? x+10 : x-floatWidth-10));
      const fy = Math.max(2, Math.min(height-floatHeight-2, t+2));
      c.save();
      c.shadowColor = "#203d302a"; c.shadowBlur=9; c.shadowOffsetY=2;
      c.beginPath(); c.roundRect(fx,fy,floatWidth,floatHeight,5); c.fillStyle="#fff"; c.fill();
      c.restore();
      label(c, frequencies[i].toFixed(3)+" GHz", fx+9, fy+13, { weight:600, color:"#1f4437" });
      values.forEach((k,j) => {
        const y = fy+31+j*17;
        disk(c,fx+11,y,2.7,colors[k]);
        label(c,k,fx+19,y);
        label(c,series[k][i].toFixed(2)+" dB",fx+floatWidth-8,y,{align:"right"});
      });
    });

    if (!state || state.listening) return;
    state.listening = true;
    const move = i => { if (i !== state.hover) { state.hover = i; state.draw(); } };
    canvas.addEventListener("pointermove", e => {
      const g = state.track;
      if (!g) return;
      const rect = canvas.getBoundingClientRect(), px = e.clientX - rect.left, py = e.clientY - rect.top;
      if (px < g.l || px > g.r || py < g.t || py > g.b) return move(null);
      const f = g.frequencies, value = f[0]+(f.at(-1)-f[0])*(px-g.l)/(g.r-g.l);
      let lo = 0, hi = f.length - 1;
      while (lo < hi) {
        const mid = Math.floor((lo+hi)/2);
        if (f[mid] < value) lo = mid+1; else hi = mid;
      }
      move(lo && value-f[lo-1] < f[lo]-value ? lo-1 : lo);
    });
    canvas.addEventListener("pointerleave", () => move(null));
    canvas.addEventListener("blur", () => move(null));
    canvas.addEventListener("keydown", ev => {
      if (!state.track) return;
      const end = state.track.frequencies.length-1, pos = state.hover ?? Math.floor(end/2);
      const offsets = { ArrowLeft: Math.max(0,pos-1), ArrowRight: Math.min(end,pos+1), Home: 0, End:end, Escape:null };
      if (Object.hasOwn(offsets, ev.key)) { ev.preventDefault(); move(offsets[ev.key]); }
    });
  }
  window.RFPlots = Object.freeze({ geometry, sparameters, colors });
})();
