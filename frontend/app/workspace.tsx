"use client";

import { LocalAccount } from "./local-auth";
import { UserButton } from "@clerk/nextjs";
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  AudioLines,
  CircleCheck,
  CircleHelp,
  CircleX,
  Film,
  Fingerprint,
  FlaskConical,
  History,
  Image as ImageIcon,
  LayoutDashboard,
  Menu,
  Moon,
  ShieldCheck,
  Sun,
  UploadCloud,
} from "lucide-react";

const modalities = {
  image: {
    label: "Image",
    icon: ImageIcon,
    formats: ".jpg,.jpeg,.png,.webp",
    description: "Examine photographs, generated images, and material edits.",
  },
  audio: {
    label: "Audio",
    icon: AudioLines,
    formats: ".wav,.mp3,.flac,.m4a,.ogg,.opus,.amr,.aac,.mpeg,.mp4,.3gp",
    description:
      "Inspect speech for evidence of synthesis or voice manipulation.",
  },
  video: {
    label: "Video",
    icon: Film,
    formats: ".mp4,.mov,.avi,.webm",
    description: "Inspect footage for signs of synthetic generation or facial manipulation.",
  },
};
type Media = keyof typeof modalities;
type Page = "home" | "dashboard" | "history" | "metrics" | "method" | Media;
type Model = {
  id: Media;
  name: string;
  available: boolean;
  checkpoint: string;
  limitation: string;
};
type Result = {
  id: string;
  media: Media;
  predicted_class: string;
  confidence: number | null;
  probabilities: Record<string, number>;
  calibrated: boolean;
  model: string;
  version: string;
  processing_ms: number;
  findings: string[];
  grad_cam?: string | null;
  limitations: string[];
  timeline: { time: number; score: number }[];
};
type Metrics = {
  status: string;
  scope?: "pilot" | "benchmark";
  reason?: string;
  modality?: string;
  dataset?: string;
  accuracy?: number;
  balanced_accuracy?: number;
  macro_f1?: number;
  samples?: number;
};
const names: Record<Page, string> = {
  home: "Overview",
  dashboard: "Dashboard",
  image: "Image analysis",
  audio: "Audio analysis",
  video: "Video analysis",
  history: "History",
  metrics: "Evaluation",
  method: "Methodology",
};
const nav = {
  dashboard: LayoutDashboard,
  image: ImageIcon,
  audio: AudioLines,
  video: Film,
  history: History,
  metrics: FlaskConical,
  method: CircleHelp,
};
const pct = (score: number) => `${Math.round(score * 100)}%`;
const isPage = (value: string): value is Page => Object.hasOwn(names, value);

async function get<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(
      typeof body?.detail === "string"
        ? body.detail
        : `Request failed (${response.status}).`,
    );
  }
  return response.json() as Promise<T>;
}

export default function Home({ accountsEnabled = false, localAccount }: {
  accountsEnabled?: boolean;
  localAccount?: string;
}) {
  const defaultPage = accountsEnabled || localAccount ? "dashboard" : "home";
  const [page, setPage] = useState<Page>(defaultPage);
  const [theme, setTheme] = useState("light");
  const [menu, setMenu] = useState(false);
  const [models, setModels] = useState<Model[]>([]);
  const [studioMedia, setStudioMedia] = useState<Media>("image");
  const [historyState, setHistoryState] = useState("loading");
  const [history, setHistory] = useState<Result[]>([]);
  const [metrics, setMetrics] = useState<Metrics>();
  const [connectionError, setConnectionError] = useState("");
  const [selected, setSelected] = useState<Result>();

  async function refresh() {
    const results = await Promise.allSettled([
      get<Model[]>("/api/models").then(setModels),
      get<Result[]>("/api/history?limit=100").then(setHistory),
      get<Metrics>("/api/metrics").then(setMetrics),
    ]);
    setHistoryState(results[1].status === "fulfilled" ? "ready" : "offline");
    setConnectionError(
      results.some((item) => item.status === "rejected")
        ? "Some workspace data could not be loaded."
        : "",
    );
  }

  useEffect(() => {
    const sync = () => {
      const hash = location.hash.slice(1);
      setPage(isPage(hash) ? hash : defaultPage);
      setMenu(false);
      setSelected(undefined);
    };
    sync();
    setTheme(localStorage.getItem("deepshield-theme") ?? "light");
    void refresh();
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, [defaultPage]);

  const online = models.filter((model) => model.available).length;
  return (
    <div className="shell" data-theme={theme}>
      <aside
        className={menu ? "sidebar opened" : "sidebar"}
        aria-label="Workspace navigation"
      >
        <a className="brand" href="#home" onClick={() => setMenu(false)}>
          <span className="brandMark">
            <ShieldCheck size={22} />
          </span>{" "}
          DeepShield <strong>AI</strong>
        </a>
        <div className="sidebarBody">
          <span className="navLabel">Workspace</span>
          {Object.entries(nav).map(([key, Icon]) => (
            <a
              key={key}
              href={`#${key}`}
              aria-current={page === key ? "page" : undefined}
            >
              <Icon size={20} />
              {names[key as Page]}
            </a>
          ))}
        </div>
        <div className="sidebarFooter">
          <span className={online ? "statusDot ready" : "statusDot"} />
          {models.length
            ? `${online} of ${models.length} checkpoints installed`
            : "Model status unavailable"}
        </div>
      </aside>
      <main>
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="iconButton mobileMenu"
              aria-label="Toggle navigation"
              aria-expanded={menu}
              onClick={() => setMenu(!menu)}
            >
              <Menu size={19} />
            </button>
            <span>DeepShield AI</span>
            <span aria-hidden>/</span>
            <strong>{names[page]}</strong>
          </div>
          <div className="topbarActions">
            <button
              className="iconButton"
              aria-label={
                theme === "dark"
                  ? "Switch to light theme"
                  : "Switch to dark theme"
              }
              onClick={() => {
                const next = theme === "dark" ? "light" : "dark";
                setTheme(next);
                localStorage.setItem("deepshield-theme", next);
              }}
            >
              {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </button>
            {accountsEnabled && <UserButton />}
            {localAccount && <LocalAccount name={localAccount} />}
          </div>
        </header>
        <div className="content">
          {connectionError && (
            <div className="notice" role="status">
              {connectionError}{" "}
              <button onClick={() => void refresh()}>Retry</button>
            </div>
          )}
          {page === "home" && (
            <>
              <section className="hero">
                <div>
                  <div className="eyebrow">
                    <Activity size={15} /> Local media forensics
                  </div>
                  <h1>Examine the evidence.</h1>
                  <p>
                    Analyze images, speech, and video for signs of synthetic or
                    manipulated content. Review the signals behind each result
                    in one workspace.
                  </p>
                  <a className="primary" href="#dashboard">
                    Open workspace <ArrowRight size={17} />
                  </a>
                </div>
                <div className="heroGraphic" aria-hidden="true">
                  <div className="scope">
                    <div className="scopeInner">
                      <ShieldCheck size={65} strokeWidth={1.2} />
                    </div>
                  </div>
                  <span className="coordinate top">+</span>
                  <span className="coordinate bottom">+</span>
                </div>
              </section>
              <h2>Choose a modality</h2>
              <Cards models={models} />
              <section className="methodStrip">
                <FlaskConical size={25} />
                <div>
                  <h2>How analysis works</h2>
                  <p>
                    Validate the file, apply the modality’s model, and review
                    its scores and limitations.
                  </p>
                </div>
                <a href="#method">
                  Read methodology <ArrowRight size={16} />
                </a>
              </section>
            </>
          )}
          {page === "dashboard" && (
            <>
              <section className="studioHero">
                <div>
                  <h1>Media forensics studio</h1>
                  <p>Inspect an image, a voice recording, or a video for evidence of AI generation.</p>
                </div>
                <Fingerprint className="studioPrint" aria-hidden="true" strokeWidth={0.8} />
              </section>
              <h2 className="studioSectionTitle">Choose what to analyze</h2>
              <div className="studioModes" role="group" aria-label="Analysis type">
                {(Object.keys(modalities) as Media[]).map((key) => {
                  const Icon = modalities[key].icon;
                  return (
                    <button
                      key={key}
                      data-media={key}
                      aria-pressed={studioMedia === key}
                      onClick={() => setStudioMedia(key)}
                    >
                      <span className="studioModeIcon"><Icon size={23} /></span>
                      <span>{names[key]}</span>
                      <ArrowRight className="studioModeArrow" size={16} />
                    </button>
                  );
                })}
              </div>
              <Analyzer key={studioMedia} embedded media={studioMedia}
                model={models.find((model) => model.id === studioMedia)}
                onResult={() => void refresh()} />
              <div className="headingRow">
                <h2>Recent analyses</h2>
                <a href="#history">
                  View history <ArrowRight size={16} />
                </a>
              </div>
              {historyState === "ready" ? <HistoryList history={history.slice(0, 5)} select={setSelected} /> : <p className="panel muted">{historyState === "loading" ? "Loading history…" : "History is unavailable. Reconnect to the API to load recent analyses."}</p>}
              {selected && <ResultView result={selected} />}
            </>
          )}
          {(page === "image" || page === "audio" || page === "video") && (
            <Analyzer
              key={page}
              media={page}
              model={models.find((model) => model.id === page)}
              onResult={() => void refresh()}
            />
          )}
          {page === "history" && (
            <>
              <Heading
                title="Analysis history"
                subtitle="The local workspace stores scores and findings. Uploaded media is discarded after processing."
              />
              <HistoryList history={history} select={setSelected} />
              {selected && <ResultView result={selected} />}
            </>
          )}
          {page === "metrics" && (
            <>
              <Heading
                title="Model evaluation"
                subtitle="Performance measured on labeled media independent of training."
              />
              {metrics?.status === "measured" &&
              metrics.accuracy !== undefined ? (
                <section className="panel">
                  <h2>
                    {metrics.modality} · {metrics.dataset}
                  </h2>
                  {metrics.scope === "pilot" && (
                    <p>Limited pilot. Results apply to this sample only.</p>
                  )}
                  <p>
                    Accuracy {pct(metrics.accuracy)} across {metrics.samples}{" "}
                    samples
                  </p>
                  <p>
                    Balanced accuracy {pct(metrics.balanced_accuracy ?? 0)} ·
                    Macro F1 {pct(metrics.macro_f1 ?? 0)}
                  </p>
                  <a href="/api/metrics" download="deepshield-metrics.json">
                    Download evaluation JSON
                  </a>
                </section>
              ) : (
                <div className="panel">
                  <h2>Independent results unavailable</h2>
                  <p>
                    {metrics?.reason ??
                      "An evaluation report is required to display accuracy."}
                  </p>
                </div>
              )}
              <h2>Model registry</h2>
              <Cards models={models} />
            </>
          )}
          {page === "method" && (
            <>
              <Heading
                title="Methodology"
                subtitle="What the models look for and how to interpret their output."
              />
              <div className="panel prose">
                <h2>Analysis pipeline</h2>
                <ol>
                  <li>Validate the file format, size, and decoded media.</li>
                  <li>
                    Run the applicable checkpoint and aggregate model scores.
                  </li>
                  <li>
                    Return class scores, observations, limitations, and an
                    inconclusive result when evidence is insufficient.
                  </li>
                </ol>
                <h2>Interpreting a score</h2>
                <p>
                  Scores are uncalibrated estimates. Treat them as one piece of
                  evidence alongside provenance and independent review.
                </p>
                <h2>Privacy</h2>
                <p>
                  Media is processed locally and removed after the request.
                  Result metadata remains in the local database. Run the service
                  on a trusted machine.
                </p>
              </div>
            </>
          )}
          <footer>
            <ShieldCheck size={15} /> DeepShield AI{" "}
            <span>Probabilistic media analysis</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

function Heading({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <section className="heading">
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </section>
  );
}

function Cards({ models }: { models: Model[] }) {
  return (
    <div className="cards">
      {Object.entries(modalities).map(([key, item]) => {
        const model = models.find((model) => model.id === key);
        return (
          <a className="card" key={key} href={`#${key}`}>
            <div className="cardTop">
              <span className="tileIcon">
                <item.icon size={22} />
              </span>
              <span className={model?.available ? "available" : "muted"}>
                <i
                  className={model?.available ? "statusDot ready" : "statusDot"}
                />
                {model
                  ? model.available
                    ? "Checkpoint installed"
                    : "Checkpoint required"
                  : "Status unavailable"}
              </span>
            </div>
            <h3>{item.label} analysis</h3>
            <p>{item.description}</p>
            <span className="cardLink">
              Open tool <ArrowRight size={15} />
            </span>
          </a>
        );
      })}
    </div>
  );
}

function Analyzer({
  media,
  embedded = false,
  model,
  onResult,
}: {
  media: Media;
  embedded?: boolean;
  model?: Model;
  onResult: () => void;
}) {
  const item = modalities[media];
  const input = useRef<HTMLInputElement>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [waveform, setWaveform] = useState<number[]>([]);

  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [gradCam, setGradCam] = useState(false);
  const supportsGradCam = media === "image" && model?.checkpoint === "image_binary/best.pth";
  const [result, setResult] = useState<Result>();
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  async function readWaveform(duration: number) {
    if (
      !file ||
      file.size > 10 * 1024 * 1024 ||
      !Number.isFinite(duration) ||
      duration > 180 ||
      !window.AudioContext
    )
      return;
    const context = new AudioContext();
    try {
      const decoded = await context.decodeAudioData(await file.arrayBuffer());
      if (audio.current?.getAttribute("src") !== preview) return;
      const samples = decoded.getChannelData(0);
      const step = Math.max(1, Math.floor(samples.length / 64));
      setWaveform(
        Array.from({ length: 64 }, (_, index) => {
          let peak = 0;
          for (
            let i = index * step;
            i < Math.min(samples.length, (index + 1) * step);
            i += 2
          ) {
            peak = Math.max(peak, Math.abs(samples[i]));
          }
          return peak;
        }),
      );
    } catch {
      // Browser decoding support varies by codec. Playback and server inference are independent.
    } finally {
      await context.close();
    }
  }
  function seek(time: number) {
    const player = audio.current ?? video.current;
    if (player && Number.isFinite(player.duration))
      player.currentTime = Math.min(time, player.duration);
  }
  function choose(file?: File) {
    if (!file) return;
    setError("");
    setResult(undefined);
    setFile(undefined);
    setPreview("");
    setWaveform([]);
    if (
      !item.formats
        .split(",")
        .some((ext) => file.name.toLowerCase().endsWith(ext))
    ) {
      setError("Choose a file in a supported format.");
      return;
    }
    if (file.size === 0 || file.size > 50 * 1024 * 1024) {
      setError("Choose a non-empty file up to 50 MiB.");
      return;
    }
    setFile(file);
  }
  async function submit() {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      const payload = new FormData();
      payload.append("file", file);
      if (supportsGradCam && gradCam) payload.append("grad_cam", "true");
      setResult(
        await get<Result>(`/api/analyze/${media}`, {
          method: "POST",
          body: payload,
        }),
      );
      onResult();
    } catch (exception) {
      setError(
        exception instanceof Error ? exception.message : "Analysis failed.",
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      {!embedded && <Heading title={names[media]} subtitle={item.description} />}
      <div className="analysisGrid">
        <section className="panel">
          <h2>{embedded ? `Upload ${media}` : "Upload media"}</h2>
          <input
            ref={input}
            type="file"
            accept={item.formats}
            hidden
            onChange={(event) => {
              choose(event.target.files?.[0]);
              event.target.value = "";
            }}
          />
          <button
            type="button"
            className={`dropzone ${dragging ? "dragging" : ""}`}
            disabled={busy}
            onClick={() => input.current?.click()}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(!busy);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              if (!busy) choose(event.dataTransfer.files[0]);
            }}
          >
            <UploadCloud size={30} />
            <strong>Drop a file or browse</strong>
            <span>
              {item.formats
                .replaceAll(".", "")
                .toUpperCase()
                .replaceAll(",", " · ")}{" "}
              · Up to 50 MiB
            </span>
          </button>
          {file && (
            <div className="file">
              <span>{file.name}</span>
              <small>{(file.size / 1024 / 1024).toFixed(2)} MiB</small>
            </div>
          )}
          {preview &&
            (media === "image" ? (
              <img
                className="preview"
                src={preview}
                alt="Selected file preview"
              />
            ) : media === "audio" ? (
              <audio
                ref={audio}
                className="preview"
                controls
                src={preview}
                onLoadedMetadata={(event) =>
                  void readWaveform(event.currentTarget.duration)
                }
              />
            ) : (
              <video ref={video} className="preview" controls src={preview} />
            ))}
          {waveform.length > 0 && (
            <div
              className="waveform"
              role="img"
              aria-label="Waveform of the uploaded audio"
            >
              {waveform.map((peak, index) => (
                <i
                  key={index}
                  style={{ height: `${Math.max(4, peak * 100)}%` }}
                />
              ))}
            </div>
          )}
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          {supportsGradCam && (
            <label className="gradCamOption">
              <input
                type="checkbox"
                checked={gradCam}
                disabled={busy}
                onChange={(event) => setGradCam(event.currentTarget.checked)}
              />
              Show Grad-CAM heatmap
            </label>
          )}
          <button
            className="primary"
            disabled={!file || busy || !model?.available}
            onClick={() => void submit()}
          >
            {busy ? "Analyzing…" : "Run analysis"} <ArrowRight size={17} />
          </button>
          {busy && <progress aria-label="Analysis in progress" />}
        </section>
        <section className="panel modelPanel">
          <span className="tileIcon">
            <Activity size={21} />
          </span>
          <h2>Detection model</h2>
          <p>{model?.name ?? "Model information unavailable"}</p>
          {model && !model.available && (
            <p className="notice">
              Install <code>{model.checkpoint}</code> to enable analysis.
            </p>
          )}
          <p>{model?.limitation}</p>
        </section>
      </div>
      {result && <ResultView result={result} onSeek={seek} />}
    </>
  );
}

function verdictFor(prediction: string) {
  switch (prediction.toLowerCase()) {
    case "real":
      return { label: "Real", icon: CircleCheck, tone: "real" };
    case "manipulated":
    case "fake":
    case "ai-generated":
    case "synthetic":
      return { label: "Fake", icon: CircleX, tone: "fake" };
    case "edited":
      return { label: "Edited", icon: CircleHelp, tone: "inconclusive" };
    default:
      return { label: "Inconclusive", icon: CircleHelp, tone: "inconclusive" };
  }
}

function HistoryList({
  history,
  select,
}: {
  history: Result[];
  select: (result: Result) => void;
}) {
  if (!history.length)
    return <p className="panel muted">No analyses have been recorded yet.</p>;
  return (
    <ul className="history">
      {history.map((item) => (
        <li key={item.id}>
          <button onClick={() => select(item)}>
            <span>{names[item.media]}</span>
            <strong>{verdictFor(item.predicted_class).label}</strong>
            <span>{Math.round(item.processing_ms)} ms</span>
            <ArrowRight size={16} />
          </button>
        </li>
      ))}
    </ul>
  );
}

function ResultView({
  result,
  onSeek,
}: {
  result: Result;
  onSeek?: (time: number) => void;
}) {
  const [time, setTime] = useState<number>();
  const timeline = result.timeline;
  const { label, icon: Icon, tone } = verdictFor(result.predicted_class);
  const heading = (
    <h2 className="mediaVerdict" data-tone={tone}>
      <Icon size={32} aria-hidden="true" />
      {label}
    </h2>
  );
  if (result.media === "audio") {
    return <section className="panel result" aria-live="polite">{heading}</section>;
  }
  return (
    <section className="panel result" aria-live="polite">
      <div className="headingRow">
        {heading}
        <a className="secondary" href={`/api/reports/${result.id}`}>
          <ArrowDownToLine size={17} /> Report
        </a>
      </div>
      {result.confidence !== null && (
        <p>
          {Object.values(result.probabilities).some((score) => score > result.confidence!)
            ? "Model score"
            : "Top model score"}{" "}
          <strong>{pct(result.confidence)}</strong> ·{" "}
          {result.calibrated ? "calibrated" : "uncalibrated"}
        </p>
      )}
      <div className="scores">
        {Object.entries(result.probabilities).map(([className, score]) => (
          <div className="scoreTile" key={className} data-tone={verdictFor(className).tone}>
            <div>
              <span>{className.toLowerCase() === "real" ? "Real" : className}</span>
              <strong>{pct(score)}</strong>
            </div>
            <meter aria-label={className} min={0} max={1} value={score}>
              {pct(score)}
            </meter>
          </div>
        ))}
      </div>
      {result.grad_cam && (
        <figure className="gradCam">
          <h3>Grad-CAM heatmap</h3>
          {/* The API returns a PNG generated from the model input for this request. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={result.grad_cam}
            alt={`Regions supporting the ${result.predicted_class} prediction`}
            width={224}
            height={224}
          />
          <figcaption>
            Brighter areas contributed more to the predicted class in the model’s input crop.
          </figcaption>
        </figure>
      )}
      {timeline.length > 0 && (
        <div>
          <h3>Model scores over time</h3>
          <div className="timeline" aria-label="Per-window scores">
            {timeline.map((point, index) => (
              <button
                key={index}
                title={`${point.time}s · ${pct(point.score)}`}
                aria-label={`${point.time} seconds, ${pct(point.score)}`}
                onClick={() => {
                  setTime(index);
                  onSeek?.(point.time);
                }}
                style={{ height: `${Math.max(point.score * 100, 3)}%` }}
              />
            ))}
          </div>
          {time !== undefined && timeline[time] && (
            <p>
              {timeline[time].time}s · {pct(timeline[time].score)}
            </p>
          )}
        </div>
      )}
      {result.findings.map((finding) => (
        <p key={finding}>{finding}</p>
      ))}
      <ul>
        {result.limitations.map((limit) => (
          <li key={limit}>{limit}</li>
        ))}
      </ul>
      <small>
        Analysis {result.id} · {Math.round(result.processing_ms)} ms
      </small>
    </section>
  );
}
