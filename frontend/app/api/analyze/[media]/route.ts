const mediaTypes = new Set(["image", "audio", "video"]);
const uploadHeaders = [
  "content-type", "content-length", "origin", "cookie",
  "x-deepshield-user", "x-deepshield-proxy-token",
];
const timeoutMs = 180_000;

export async function POST(request: Request, { params }: { params: Promise<{ media: string }> }) {
  const { media } = await params;
  if (!mediaTypes.has(media)) {
    return Response.json({ detail: "Unsupported analysis type." }, { status: 404 });
  }

  const headers = new Headers();
  for (const name of uploadHeaders) {
    const value = request.headers.get(name);
    if (value !== null) headers.set(name, value);
  }

  const api = process.env.DEEPSHIELD_API ?? "http://127.0.0.1:8010";
  const deadline = AbortSignal.timeout(timeoutMs);
  try {
    const options: RequestInit & { duplex: "half" } = {
      method: "POST",
      body: request.body,
      headers,
      duplex: "half",
      redirect: "manual",
      signal: AbortSignal.any([request.signal, deadline]),
    };
    const upstream = await fetch(`${api}/api/analyze/${media}`, options);
    const result = await upstream.arrayBuffer();
    return new Response(result, {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") ?? "application/json",
        "Cache-Control": "private, no-store",
      },
    });
  } catch (error) {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    console.error("Analysis connection failed", { media, error });
    return Response.json({
      detail: deadline.aborted
        ? "Analysis took too long. Try a smaller file or try again after the backend is available."
        : "The analysis service disconnected. Check the backend terminal before retrying.",
    }, { status: deadline.aborted ? 504 : 502 });
  }
}
