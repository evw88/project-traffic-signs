// Proxies one live video frame to the Python inference service
// (server/infer_api.py) -> POST /infer_track, which runs YOLO + ByteTrack
// (Kalman-predicted boxes, stable track ids across frames).
// Forwarded query parameters (e.g. ?conf=...&imgsz=...&reset=1) pass unchanged.
export const runtime = "nodejs";

export async function POST(req) {
  const backend = process.env.MODEL_API_URL || "http://127.0.0.1:8001";
  try {
    const form = await req.formData();
    const file = form.get("image");
    if (!file || typeof file === "string") {
      return Response.json({ error: "no image in request" }, { status: 400 });
    }
    const fd = new FormData();
    fd.append("image", file, file.name || "frame.jpg");
    const qs = new URL(req.url).search; // forward ?conf=...&imgsz=...&reset=...
    const r = await fetch(`${backend}/infer_track${qs}`, { method: "POST", body: fd });
    const body = await r.json();
    return Response.json(body, { status: r.status });
  } catch (e) {
    return Response.json(
      { error: `model service unreachable at ${backend} — start it with: python server/infer_api.py` },
      { status: 502 }
    );
  }
}
