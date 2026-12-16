"use client";

import { useState, useRef, useEffect } from "react";

export default function Page() {
  const [mode, setMode] = useState("image"); // "image" | "video"

  // — image mode —
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);

  // — shared —
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [drag, setDrag] = useState(false);

  // — video (live) mode —
  const [videoName, setVideoName] = useState("");
  const [videoURL, setVideoURL] = useState(null);
  const [live, setLive] = useState(false);
  const [liveDets, setLiveDets] = useState([]);
  const [liveStats, setLiveStats] = useState({ frames: 0, signs: 0, classes: {} });
  const [vstats, setVStats] = useState({ playing: false, w: 0, h: 0, sent: 0, ok: 0, http: null });

  // Fixed single best configuration (no user-exposed parameters):
  // conf = 0.25, imgsz = 640 (best balance for small/far traffic signs).
  const DEF_CONF = 0.25;
  const DEF_IMGSZ = 640;

  // Video frame grab rate (no best-frame selection in detection).
  const GRAB_MS = 100;            // grab a frame every 100 ms while playing
  const CAP_MAX_SIDE = 1280;      // cap capture size for speed (boxes scaled back)

  const inputRef = useRef(null);
  const videoRef = useRef(null);
  const overlayRef = useRef(null); // canvas drawn on top of the playing video
  const captureRef = useRef(null); // hidden canvas that grabs frames
  const busyRef = useRef(false);   // one request at a time
  const timerRef = useRef(null);   // setInterval frame grabber
  const renderRef = useRef(null);  // requestAnimationFrame overlay loop
  const capWRef = useRef(0);
  const capHRef = useRef(0);
  const zeroRef = useRef(0);       // videoWidth===0 watchdog

  // Latest detections — used for instant overlay rendering.
  const latestDetsRef = useRef([]);

  useEffect(() => {
    return () => {
      stopLive();
      if (timerRef.current) clearInterval(timerRef.current);
      if (renderRef.current) cancelAnimationFrame(renderRef.current);
    };
  }, []);

  function resetLiveStats() {
    setLiveDets([]);
    setLiveStats({ frames: 0, signs: 0, classes: {} });
    latestDetsRef.current = [];
    busyRef.current = false;
    zeroRef.current = 0;
    resetVStats();
  }

  function resetVStats() {
    setVStats({ playing: false, w: 0, h: 0, sent: 0, ok: 0, http: null });
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    const ar = (a[2] - a[0]) * (a[3] - a[1]);
    const br = (b[2] - b[0]) * (b[3] - b[1]);
    return inter / (ar + br - inter + 1e-6);
  }

  // Send a single captured frame for detection.
  async function sendFrame(blob) {
    if (busyRef.current) return;
    busyRef.current = true;
    try {
      const fd = new FormData();
      fd.append("image", new File([blob], "frame.jpg", { type: "image/jpeg" }));
      const r = await fetch(`/api/infer?conf=${DEF_CONF}&imgsz=${DEF_IMGSZ}`, {
        method: "POST",
        body: fd,
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
      const dets = data.detections || [];
      latestDetsRef.current = dets;
      setLiveStats((s) => {
        const classes = { ...s.classes };
        dets.forEach((d) => { classes[d.class_name] = (classes[d.class_name] || 0) + 1; });
        return { frames: s.frames + 1, signs: s.signs + dets.length, classes };
      });
      setVStats((s) => ({ ...s, sent: s.sent + 1, ok: s.ok + 1, http: r.status }));
    } catch (e) {
      console.error("frame infer failed:", e);
      setVStats((s) => ({ ...s, sent: s.sent + 1 }));
    } finally {
      busyRef.current = false;
    }
  }

  function grabFrame() {
    const v = videoRef.current;
    const c = captureRef.current;
    if (!v || !c) return;
    if (v.paused || v.ended) { setVStats((s) => ({ ...s, playing: false })); return; }
    if (!v.videoWidth) {
      zeroRef.current += 1;
      if (zeroRef.current > 20) {
        setError("The video never decoded — convert it to mp4/H.264 and try again.");
        stopLive();
      }
      return;
    }
    zeroRef.current = 0;

    const iw = v.videoWidth, ih = v.videoHeight;
    const scale = Math.min(1, CAP_MAX_SIDE / iw, CAP_MAX_SIDE / ih);
    const capW = Math.round(iw * scale) || iw;
    const capH = Math.round(ih * scale) || ih;
    capWRef.current = capW;
    capHRef.current = capH;
    c.width = capW;
    c.height = capH;
    c.getContext("2d", { alpha: false }).drawImage(v, 0, 0, capW, capH);

    c.toBlob(
      (blob) => {
        if (!blob) return;
        sendFrame(blob);
      },
      "image/jpeg",
      0.7
    );
  }

  // Continuously paint the latest detections on the overlay so boxes
  // appear on the video as soon as any frame comes back.
  function renderOverlay() {
    if (!live) return;
    const v = videoRef.current;
    const dets = latestDetsRef.current || [];
    const ov = overlayRef.current;
    let ow = 0, oh = 0;
    if (v) {
      const r = v.getBoundingClientRect();
      ow = Math.round(r.width) || 0;
      oh = Math.round(r.height) || 0;
    }
    ov.width = ow;
    ov.height = oh;
    const sx = capWRef.current ? ow / capWRef.current : 1;
    const sy = capHRef.current ? oh / capHRef.current : 1;
    const scaled = dets.map((d) => ({
      ...d,
      box: [d.box[0] * sx, d.box[1] * sy, d.box[2] * sx, d.box[3] * sy],
    }));
    setLiveDets(scaled);
    drawOverlay(ow, oh, scaled);
    renderRef.current = requestAnimationFrame(renderOverlay);
  }

  function stopLive() {
    setLive(false);
    if (timerRef.current) { clearInterval(timerRef.current); timerRef.current = null; }
    if (renderRef.current) { cancelAnimationFrame(renderRef.current); renderRef.current = null; }
    busyRef.current = false;
  }

  function toggleLive() {
    if (live) { stopLive(); return; }
    const v = videoRef.current;
    if (!v || !videoURL) return;
    setError(null);
    resetLiveStats();
    resetVStats();
    if (v.paused || v.ended) v.play().catch(() => {});
    setLive(true);
    timerRef.current = setInterval(grabFrame, GRAB_MS);
    grabFrame();
    renderOverlay();
  }

  function drawOverlay(w, h, detections) {
    const cv = overlayRef.current;
    if (!cv) return;
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = "round";
    ctx.textBaseline = "top";
    const lw = Math.max(2, Math.round(w / 320));
    const font = Math.max(12, Math.round(w / 56));
    const pad = 3, th = font + pad * 2;
    ctx.font = `${font}px "Segoe UI", sans-serif`;
    for (const d of detections) {
      const [x1, y1, x2, y2] = d.box;
      ctx.lineWidth = lw;
      ctx.strokeStyle = "#ffc400";
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const l1 = `${d.class_name} ${Math.round(d.confidence * 100)}%`;
      const ly1 = Math.max(0, y1 - th - 2);
      ctx.fillStyle = "rgba(30, 20, 0, .78)";
      ctx.fillRect(x1, ly1, ctx.measureText(l1).width + pad * 2, th);
      ctx.fillStyle = "#ffd54a";
      ctx.fillText(l1, x1 + pad, ly1 + pad);
    }
  }

  function resetAll() {
    stopLive();
    if (mode === "image") {
      if (preview) URL.revokeObjectURL(preview);
      setFile(null); setPreview(null);
    } else {
      if (videoURL) URL.revokeObjectURL(videoURL);
      setVideoName(""); setVideoURL(null);
    }
    setResult(null); setError(null);
    resetLiveStats();
  }

  function pick(f) {
    if (!f) return;
    if (f.type.startsWith("video/")) return pickVideo(f);
    if (!f.type.startsWith("image/")) return;
    stopLive();
    setError(null); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    if (videoURL) URL.revokeObjectURL(videoURL);
    setMode("image");
    setVideoName(""); setVideoURL(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
    resetLiveStats();
  }

  function pickVideo(f) {
    stopLive();
    setError(null); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    if (videoURL) URL.revokeObjectURL(videoURL);
    setMode("video");
    setFile(null); setPreview(null);
    setVideoName(f.name);
    setVideoURL(URL.createObjectURL(f));
    resetLiveStats();
  }

  function switchMode(m) {
    if (m === mode) return;
    stopLive();
    setError(null); setResult(null);
    if (preview) URL.revokeObjectURL(preview);
    if (videoURL) URL.revokeObjectURL(videoURL);
    setFile(null); setPreview(null); setVideoName(""); setVideoURL(null);
    resetLiveStats();
    setMode(m);
  }

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("image", file);
      const r = await fetch(`/api/infer?conf=${DEF_CONF}&imgsz=${DEF_IMGSZ}`, {
        method: "POST",
        body: fd,
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || data.detail || `HTTP ${r.status}`);
      setResult(data);
    } catch (e) {
      setError(e.message + " — make sure the model server is running:  python server/infer_api.py");
    } finally {
      setLoading(false);
    }
  }

  function onDrop(e) {
    e.preventDefault();
    setDrag(false);
    pick(e.dataTransfer.files?.[0]);
  }

  return (
    <div className="page">
      <div className="hero">
        <h1>🚦 Traffic Sign Recognition</h1>
        <p>
          Unified YOLO + Transformer + LSTM model detects and classifies traffic signs.<br />
          Upload a photo — or drop dashcam footage and watch live detection.<br />
          Video mode processes frames as they play (no best-frame selection in detection).
        </p>
      </div>

      <div className="modebar">
        <button className={`modebtn ${mode === "image" ? "on" : ""}`} onClick={() => switchMode("image")}>🖼 Photo</button>
        <button className={`modebtn ${mode === "video" ? "on" : ""}`} onClick={() => switchMode("video")}>🎥 Dashcam video</button>
      </div>

      <div
        className={`card ${drag ? "dropzone drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
      >
        {mode === "image" ? (
          <>
            <div className="dropzone" onClick={() => inputRef.current?.click()}>
              <p style={{ margin: 0 }}>
                {file ? <>Selected: <strong>{file.name}</strong></> : <>Drag &amp; drop an image here, or <strong>browse</strong></>}
              </p>
              {preview && <img className="preview" src={preview} alt="selected" />}
            </div>
            <div className="row">
              <button className="btn" disabled={!file || loading} onClick={analyze}>
                {loading ? "Analyzing…" : "🔍 Detect signs"}
              </button>
              {file && (
                <button className="btn" style={{ background: "#22304d" }} disabled={loading} onClick={resetAll}>
                  Clear
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="dropzone" onClick={() => inputRef.current?.click()}>
              <p style={{ margin: 0 }}>
                {videoName
                  ? <>Selected: <strong>{videoName}</strong> — press ▶ start for live detection</>
                  : <>Drag &amp; drop a dashcam video (mp4/avi/webm), or <strong>browse</strong></>}
              </p>
            </div>
            {videoURL && (
              <div className="video-wrap">
                <video
                  ref={videoRef}
                  src={videoURL}
                  controls
                  muted
                  playsInline
                  onEnded={stopLive}
                  onError={() => {
                    stopLive();
                    setError("The browser can't play this video file (unsupported codec) — convert to mp4/H.264 (VLC or HandBrake) and try again.");
                  }}
                />
                <canvas ref={overlayRef} />
                <canvas ref={captureRef} hidden />
              </div>
            )}
          </>
        )}

        <input
          ref={inputRef}
          type="file"
          accept={mode === "image" ? "image/*" : "video/*"}
          hidden
          onChange={(e) => pick(e.target.files?.[0])}
        />
      </div>

      {mode === "video" && videoURL && (
        <div className="row">
          <button className="btn" onClick={toggleLive}>
            {live ? "⏹ Stop live detection" : "▶ Start live detection"}
          </button>
          <button className="btn" style={{ background: "#22304d" }} onClick={resetAll}>
            Clear
          </button>
        </div>
      )}

      {mode === "video" && videoURL && (
        <div className="card" style={{ marginTop: 20 }}>
          <div className="livehead">
            {live && <span className="dot" />}
            {live ? "Live detection running" : "Live detection idle — press ▶ start"}
          </div>
          <p style={{ color: "var(--muted)", fontSize: 12.5, margin: "8px 0 0" }}>
            {vstats.playing ? "▶ playing" : "⏸ not playing"}
            {vstats.w ? ` ${vstats.w}×${vstats.h}` : " (no frames decoded)"}
            {" · "}requests sent <strong style={{ color: "var(--text)" }}>{vstats.sent}</strong>
            {vstats.http != null && <>{" · "}last HTTP <strong style={{ color: "var(--text)" }}>{vstats.http}</strong></>}
            {!live && !vstats.sent && <> — start the video and press ▶ start</>}
          </p>
          {liveStats.signs > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
              <span className="chip orange">🎞 frames {liveStats.frames}</span>
              <span className="chip orange">signs {liveStats.signs}</span>
              {Object.entries(liveStats.classes).map(([cls, n]) => (
                <span key={cls} className="chip">{cls} × {n}</span>
              ))}
            </div>
          )}
          {liveDets.length === 0 ? (
            <p style={{ textAlign: "center", color: "var(--muted)", margin: "10px 0 0" }}>
              {live ? "Detecting on frames…" : "Detections appear here while the video plays."}
            </p>
          ) : (
            <div className="dets" style={{ marginTop: 10 }}>
              {liveDets.map((d, i) => (
                <div className="det" key={i}>
                  <span className="chip">{d.class_name}</span>
                  <span className="bar">{Math.round(d.confidence * 100)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {loading && (
        <div className="card" style={{ marginTop: 20, textAlign: "center" }}>
          <div className="spinner" />
          Running unified model…
        </div>
      )}

      {error && (
        <div className="card" style={{ marginTop: 20 }}>
          <div className="error">{error}</div>
        </div>
      )}

      {result && mode === "image" && (
        <div className="card result" style={{ marginTop: 20 }}>
          {result.detections.length === 0
            ? <p style={{ textAlign: "center", color: "var(--muted)" }}>No traffic sign detected.</p>
            : <p style={{ margin: 0, color: "var(--muted)" }}>{result.detections.length} sign(s) detected.</p>}
          <img src={result.annotated} alt="annotated result" />
          <div className="dets">
            {result.detections.map((d, i) => (
              <div className="det" key={i}>
                <span className="chip">{d.class_name}</span>
                <span className="bar">{Math.round(d.confidence * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <p className="tip">
        API service: <code>python server/infer_api.py</code> before using the UI.<br />
        Endpoints — POST <code>/infer</code> (image & video frames) · GET <code>/health</code><br />
        Video mode grabs frames while the file plays and runs detection on each — no best-frame selection in detection (that stays in training only).<br />
        Fixed single setup: confidence {DEF_CONF} · scale {DEF_IMGSZ} px.
      </p>
    </div>
  );
}