// Proxies one second of captured frames to the Python inference service
// (server/infer_api.py) -> POST /infer_second, which picks the best-frame
// LANDMARK of the second and runs detection on it.
// Forwarded query parameters (e.g. ?conf=...&imgsz=...&top=1) pass unchanged.
export const runtime = "nodejs";

export async function POST(req) {
  const backend = process.env.MODEL_API_URL || "http://127.0.0.1:8001";
  try {
    const form = await req.formData();
    const files = form.getAll("images");
    if (!files || files.length === 0 || files.some((f) => typeof f === "string")) {
      return Response.json({ error: "no images in request" }, { status: 400 });
    }
    const fd = new FormData();
    files.forEach((f) => fd.append("images", f, f.name || "frame.jpg"));
    const qs = new URL(req.url).search; // forward ?conf=...&imgsz=...&top=...
    const r = await fetch(`${backend}/infer_second${qs}`, { method: "POST", body: fd });
    const body = await r.json();
    return Response.json(body, { status: r.status });
  } catch (e) {
    return Response.json(
      { error: `model service unreachable at ${backend} — start it with: python server/infer_api.py` },
      { status: 502 }
    );
  }
}
