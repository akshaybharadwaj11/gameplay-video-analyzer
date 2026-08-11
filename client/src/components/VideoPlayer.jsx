import React, { useEffect, useRef, useState } from "react";
import videojs from "video.js";
import "video.js/dist/video-js.css";
import "videojs-youtube";
import { MdSkipPrevious, MdSkipNext, MdPlayArrow, MdPause, MdClose, MdArrowDropDown } from "react-icons/md";

export default function VideoPlayer({
  src,
  onTimeUpdate,
  onSchemaLoaded,
  onAnalysisComplete,
  schemaLoaded = false,
  backendUrl = "http://127.0.0.1:5000",  //backendurl
  onStartTimesLoaded,
}) {
  const playerSectionRef = useRef(null);
  const videoElRef = useRef(null);
  const playerRef = useRef(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [current, setCurrent] = useState(0);
  const [stepMs, setStepMs] = useState(33.33);

  // Range selection
  const [selStart, setSelStart] = useState(null);
  const [selEnd, setSelEnd] = useState(null);
  const [dragging, setDragging] = useState(null);
  const sliderWrapRef = useRef(null);

  // Modal state (Annotate)
  const [isModalOpen, setModalOpen] = useState(false);
  const [tagInput, setTagInput] = useState("");
  const [modifierInput, setModifierInput] = useState("");
  const [downInput, setDownInput] = useState("");
  const [quickChosen, setQuickChosen] = useState(false);

  // Dropdown state + refs
  const [tagMenuOpen, setTagMenuOpen] = useState(false);
  const [modMenuOpen, setModMenuOpen] = useState(false);
  const [downMenuOpen, setDownMenuOpen] = useState(false);
  const tagComboRef = useRef(null);
  const modComboRef = useRef(null);
  const downComboRef = useRef(null);

  // Annotation snapshot (from timeline)
  const [annSnapshot, setAnnSnapshot] = useState([]);

  // Editable current time
  const [timeEdit, setTimeEdit] = useState("00:00.00");

  // Load analysis data (schema + start times)
  const dataInputRef = useRef(null);
  const [schemaFile, setSchemaFile] = useState(null);
  const [startTimesFile, setStartTimesFile] = useState(null);

  // Analyze state
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeProgress, setAnalyzeProgress] = useState(null);
  const [analyzeSucceeded, setAnalyzeSucceeded] = useState(false);
  const [toasts, setToasts] = useState([]);
  const analyzeInFlightRef = useRef(false);
  const toastTimersRef = useRef(new Map());

  // Convergence (RUN.md Step 2) state
  const [convergenceLoading, setConvergenceLoading] = useState(false);
  const [convergenceData, setConvergenceData] = useState(null);
  const [convergenceOpen, setConvergenceOpen] = useState(false);
  const [convergenceMinimized, setConvergenceMinimized] = useState(false);
  const convergenceInFlightRef = useRef(false);

  // Tracked video state
  const [trackedVideoUrl, setTrackedVideoUrl] = useState(null);
  const [showTracked, setShowTracked] = useState(false);
  const [trackedReady, setTrackedReady] = useState(false);
  const [trackedTimelineMap, setTrackedTimelineMap] = useState(null);

  // Heatmap floating window state
  const [heatmapVideoUrl, setHeatmapVideoUrl] = useState(null);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [heatmapPos, setHeatmapPos] = useState({ left: 12, top: 88 });
  const [heatmapSize, setHeatmapSize] = useState({ width: 420, height: 260 });
  const heatmapVideoRef = useRef(null);
  const heatmapWindowRef = useRef(null);
  const heatmapDragRef = useRef(null);
  const heatmapResizeRef = useRef(null);
  
  const hasSource = !!src;

  const TAG_OPTIONS = ["SPIN", "JUKE", "WALL_MOVE", "HURDLE", "TACKLE_BIG_HIT", "STIFF_ARM", "TACKLE_DIVE", "PASS_THROW", "PASS_CATCH", "TACKLE_WRAP"];
  const MODIFIER_OPTIONS = ["LEFT", "RIGHT", "IN_AIR", "FORWARD", "ON_GROUND", "ON_SIDELINE", "ON_WALL"];

  const getDefaultHeatmapPos = (side = "right") => {
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const width = heatmapSize.width;
    const height = heatmapSize.height;
    const edge = 12;
    const top = Math.max(edge, Math.min(88, vh - height - edge));
    const left = side === "left" ? edge : Math.max(edge, vw - width - edge);
    return { left, top };
  };

  const dismissToast = (id) => {
    const t = toastTimersRef.current.get(id);
    if (t) {
      clearTimeout(t);
      toastTimersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((item) => item.id !== id));
  };

  const mapSourceTimeToTrackedTime = (sourceTimeSec) => {
    const fps = Number(trackedTimelineMap?.fps);
    const segments = Array.isArray(trackedTimelineMap?.segments) ? trackedTimelineMap.segments : [];
    if (!Number.isFinite(sourceTimeSec) || !Number.isFinite(fps) || fps <= 0 || segments.length === 0) {
      return sourceTimeSec;
    }

    const sourceFrame = Math.round(sourceTimeSec * fps);
    let best = null;
    let bestDist = Number.POSITIVE_INFINITY;

    for (const seg of segments) {
      const s0 = Number(seg.source_start_frame);
      const s1 = Number(seg.source_end_frame);
      const t0 = Number(seg.tracked_start_frame);
      const t1 = Number(seg.tracked_end_frame);
      if (![s0, s1, t0, t1].every(Number.isFinite)) continue;

      if (sourceFrame >= s0 && sourceFrame <= s1) {
        const trackedFrame = t0 + (sourceFrame - s0);
        return trackedFrame / fps;
      }

      const dist = sourceFrame < s0 ? (s0 - sourceFrame) : (sourceFrame - s1);
      if (dist < bestDist) {
        bestDist = dist;
        best = { s0, s1, t0, t1 };
      }
    }

    if (!best) return sourceTimeSec;
    const boundaryTrackedFrame = sourceFrame < best.s0 ? best.t0 : best.t1;
    return boundaryTrackedFrame / fps;
  };

  const pushToast = (message, variant = "info", durationMs = 3500) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    setToasts((prev) => [...prev, { id, message, variant }].slice(-4));
    const timer = setTimeout(() => dismissToast(id), durationMs);
    toastTimersRef.current.set(id, timer);
  };

  // Receive annotation list from timeline
  useEffect(() => {
    const onState = (e) => setAnnSnapshot(Array.isArray(e.detail?.annotations) ? e.detail.annotations : []);
    window.addEventListener("at:state", onState);
    return () => window.removeEventListener("at:state", onState);
  }, []);

  useEffect(() => {
    const onSeekToTime = (e) => {
      const sourceTime = Number(e.detail?.time);
      if (!Number.isFinite(sourceTime)) return;
      const p = playerRef.current;
      if (!p) return;
      const t = showTracked ? mapSourceTimeToTrackedTime(sourceTime) : sourceTime;

      const maxT = Number.isFinite(duration) && duration > 0 ? duration : t;
      const next = Math.max(0, Math.min(t, maxT));
      p.currentTime(next);
      setCurrent(next);
      onTimeUpdate?.(next);
      playerSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    window.addEventListener("vp:seek-to-time", onSeekToTime);
    return () => window.removeEventListener("vp:seek-to-time", onSeekToTime);
  }, [duration, onTimeUpdate, showTracked, trackedTimelineMap]);

  useEffect(() => {
    const onResetSchema = () => setSchemaFile(null);
    const onResetStartTimes = () => setStartTimesFile(null);
    window.addEventListener("vp:reset-schema", onResetSchema);
    window.addEventListener("vp:reset-start-times", onResetStartTimes);
    return () => {
      window.removeEventListener("vp:reset-schema", onResetSchema);
      window.removeEventListener("vp:reset-start-times", onResetStartTimes);
    };
  }, []);

  const isYouTube = (url) => {
    if (!url) return false;
    try {
      const u = new URL(url);
      return ["www.youtube.com", "youtube.com", "youtu.be"].includes(u.hostname);
    } catch {
      return false;
    }
  };
  const isYT = isYouTube(src);

  useEffect(() => {
    const link = isYT ? src : "";
    window.dispatchEvent(new CustomEvent("vp:set-schema-meta", {
      detail: { title: "Manual Annotation", link, start: "", end: "" },
    }));
    window.dispatchEvent(new CustomEvent("vp:set-start-times-meta", {
      detail: { title: "start times", link, start: "", end: "" },
    }));
  }, [src, isYT]);

  const pad2 = (n) => String(n).padStart(2, "0");
  const formatTime = (s) => {
    if (!isFinite(s)) return "00:00.00";
    const totalHundredths = Math.round(s * 100);
    const min = Math.floor(totalHundredths / 6000);
    const sec = Math.floor((totalHundredths % 6000) / 100);
    const hund = totalHundredths % 100;
    return `${pad2(min)}:${pad2(sec)}.${pad2(hund)}`;
  };
  const parseTime = (str) => {
    if (str == null) return null;
    const s = String(str).trim();
    if (s === "") return null;
    if (/^\d+(\.\d+)?$/.test(s)) return Number(s);
    const m = s.match(/^(\d+):(\d{1,2})(?:\.(\d{1,3}))?$/);
    if (m) {
      const mm = Number(m[1]);
      const ss = Number(m[2]);
      let frac = m[3] ? Number(`0.${m[3]}`) : 0;
      frac = Math.round(frac * 100) / 100;
      return mm * 60 + ss + frac;
    }
    return null;
  };
  useEffect(() => {
    setTimeEdit(formatTime(current));
  }, [current]);

  // Init / update player
  useEffect(() => {
    if (!videoElRef.current || !hasSource) return;
    const options = { controls: false, preload: "auto", fluid: true, techOrder: ["html5", "youtube"], sources: [], youtube: { rel: 0, iv_load_policy: 3 } };
    const player = playerRef.current ?? (playerRef.current = videojs(videoElRef.current, options));
    player.off();

    player.on("loadedmetadata", () => setDuration(player.duration() || 0));
    player.on("timeupdate", () => {
      const t = player.currentTime() || 0;
      setCurrent(t);
      onTimeUpdate?.(t);
    });
    player.on("play", () => setIsPlaying(true));
    player.on("pause", () => setIsPlaying(false));

    if (showTracked && trackedVideoUrl) {
      if (player.readyState() >= 1) {
        setTrackedReady(true);
      } else {
        player.one("loadedmetadata", () => setTrackedReady(true));
      }
    } else {
      player.src(isYouTube(src) ? { src, type: "video/youtube" } : { src, type: "video/mp4" });
    }
  }, [src, hasSource, onTimeUpdate, showTracked]);

  // Dispose on unmount
  useEffect(
    () => () => {
      toastTimersRef.current.forEach((t) => clearTimeout(t));
      toastTimersRef.current.clear();
      if (playerRef.current) {
        try {
          playerRef.current.dispose();
        } catch { }
        playerRef.current = null;
      }
    },
    []
  );

  const play = async () => {
    try {
      await playerRef.current?.play();
    } catch { }
  };
  const pause = () => playerRef.current?.pause();
  const togglePlay = () => (isPlaying ? pause() : play());

  const onScrub = (e) => {
    const t = Number(e.target.value);
    const p = playerRef.current;
    if (p && !Number.isNaN(t)) {
      p.currentTime(t);
      setCurrent(t);
      onTimeUpdate?.(t);
    }
  };

  const step = (dir) => {
    const p = playerRef.current;
    if (!p) return;
    const delta = (Number(stepMs) || 0) / 1000;
    const next = Math.max(0, Math.min(duration, p.currentTime() + dir * delta));
    p.currentTime(next);
    setCurrent(next);
    onTimeUpdate?.(next);
  };

  // Hotkeys
  useEffect(() => {
    const typing = (el) => {
      if (!el) return false;
      const tag = el.tagName?.toLowerCase();
      return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
    };
    const onKey = (e) => {
      if (typing(document.activeElement)) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      }
      if (e.key === ",") {
        e.preventDefault();
        step(-1);
      }
      if (e.key === ".") {
        e.preventDefault();
        step(1);
      }
      if (e.key === "[") {
        e.preventDefault();
        if (hasSource) setSelStart(clamp(current, 0, duration));
      }
      if (e.key === "]") {
        e.preventDefault();
        if (hasSource) {
          const t = clamp(current, 0, duration);
          setSelEnd(t);
          playerRef.current?.pause();
          setIsPlaying(false);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isPlaying, stepMs, duration, current, hasSource]);

  // Selection helpers
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

  useEffect(() => {
    if (!showTracked && showHeatmap) setShowHeatmap(false);
  }, [showTracked, showHeatmap]);

  useEffect(() => {
    if (!showHeatmap) return;
    const hv = heatmapVideoRef.current;
    if (!hv) return;
    const t = Number(playerRef.current?.currentTime?.() ?? current);
    if (Number.isFinite(t)) {
      try {
        hv.currentTime = Math.max(0, t);
      } catch { }
    }
    if (isPlaying) {
      hv.play().catch(() => { });
    } else {
      hv.pause();
    }
  }, [showHeatmap, isPlaying, current]);

  useEffect(() => {
    if (!showHeatmap) return;
    const hv = heatmapVideoRef.current;
    if (!hv) return;
    if (!Number.isFinite(current)) return;
    if (Math.abs((hv.currentTime || 0) - current) > 0.12) {
      try {
        hv.currentTime = Math.max(0, current);
      } catch { }
    }
  }, [current, showHeatmap]);

  useEffect(() => {
    const onResize = () => {
      const edge = 12;
      const maxW = Math.max(300, window.innerWidth - edge * 2);
      const maxH = Math.max(190, window.innerHeight - edge * 2);
      setHeatmapSize((prev) => ({
        width: clamp(prev.width, 300, maxW),
        height: clamp(prev.height, 190, maxH),
      }));
      setHeatmapPos((prev) => {
        return {
          left: clamp(prev.left, edge, Math.max(edge, window.innerWidth - heatmapSize.width - edge)),
          top: clamp(prev.top, edge, Math.max(edge, window.innerHeight - heatmapSize.height - edge)),
        };
      });
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [heatmapSize.width, heatmapSize.height]);

  const snapHeatmapToEdge = () => {
    const el = heatmapWindowRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const edge = 12;
    const leftX = edge;
    const rightX = Math.max(edge, window.innerWidth - rect.width - edge);
    const centerX = rect.left + rect.width / 2;
    const snapLeft = centerX < window.innerWidth / 2;
    setHeatmapPos((prev) => ({
      left: snapLeft ? leftX : rightX,
      top: clamp(prev.top, edge, Math.max(edge, window.innerHeight - rect.height - edge)),
    }));
  };

  const onHeatmapDragStart = (e) => {
    if (e.button !== 0) return;
    heatmapDragRef.current = {
      dx: e.clientX - heatmapPos.left,
      dy: e.clientY - heatmapPos.top,
    };

    const onMove = (ev) => {
      const drag = heatmapDragRef.current;
      if (!drag) return;
      const edge = 12;
      setHeatmapPos({
        left: clamp(ev.clientX - drag.dx, edge, Math.max(edge, window.innerWidth - heatmapSize.width - edge)),
        top: clamp(ev.clientY - drag.dy, edge, Math.max(edge, window.innerHeight - heatmapSize.height - edge)),
      });
    };

    const onUp = () => {
      heatmapDragRef.current = null;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      snapHeatmapToEdge();
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const onHeatmapResizeStart = (e, corner) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const edge = 12;
    const minW = 300;
    const minH = 190;
    heatmapResizeRef.current = {
      corner,
      startX: e.clientX,
      startY: e.clientY,
      startLeft: heatmapPos.left,
      startTop: heatmapPos.top,
      startWidth: heatmapSize.width,
      startHeight: heatmapSize.height,
    };

    const onMove = (ev) => {
      const r = heatmapResizeRef.current;
      if (!r) return;
      const dx = ev.clientX - r.startX;
      const dy = ev.clientY - r.startY;
      const maxW = Math.max(minW, window.innerWidth - edge * 2);
      const maxH = Math.max(minH, window.innerHeight - edge * 2);

      let nextLeft = r.startLeft;
      let nextTop = r.startTop;
      let nextWidth = r.startWidth;
      let nextHeight = r.startHeight;

      if (r.corner.includes("e")) nextWidth = clamp(r.startWidth + dx, minW, maxW);
      if (r.corner.includes("s")) nextHeight = clamp(r.startHeight + dy, minH, maxH);
      if (r.corner.includes("w")) {
        nextWidth = clamp(r.startWidth - dx, minW, maxW);
        nextLeft = r.startLeft + (r.startWidth - nextWidth);
      }
      if (r.corner.includes("n")) {
        nextHeight = clamp(r.startHeight - dy, minH, maxH);
        nextTop = r.startTop + (r.startHeight - nextHeight);
      }

      nextLeft = clamp(nextLeft, edge, Math.max(edge, window.innerWidth - nextWidth - edge));
      nextTop = clamp(nextTop, edge, Math.max(edge, window.innerHeight - nextHeight - edge));

      setHeatmapPos({ left: nextLeft, top: nextTop });
      setHeatmapSize({ width: nextWidth, height: nextHeight });
    };

    const onUp = () => {
      heatmapResizeRef.current = null;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const clientXToTime = (clientX) => {
    const el = sliderWrapRef.current;
    if (!el || duration <= 0) return 0;
    const rect = el.getBoundingClientRect();
    const x = clamp(clientX - rect.left, 0, rect.width);
    const pct = rect.width === 0 ? 0 : x / rect.width;
    return clamp(pct * duration, 0, duration);
  };
  const clearSelection = () => {
    setSelStart(null);
    setSelEnd(null);
    setDragging(null);
  };
  const onOverlayMouseDown = (e) => {
    if (!hasSource) return;
    if (e.shiftKey) {
      const t = clientXToTime(e.clientX);
      setSelStart(t);
      setSelEnd(t);
      setDragging("end");
      e.preventDefault();
      return;
    }
    const t = clientXToTime(e.clientX);
    const p = playerRef.current;
    if (p) {
      p.currentTime(t);
      setCurrent(t);
      onTimeUpdate?.(t);
    }
  };
  const onStartHandleMouseDown = (e) => {
    if (!hasSource) return;
    setDragging("start");
    e.preventDefault();
    e.stopPropagation();
  };
  const onEndHandleMouseDown = (e) => {
    if (!hasSource) return;
    setDragging("end");
    e.preventDefault();
    e.stopPropagation();
  };
  useEffect(() => {
    const onMove = (e) => {
      if (!dragging) return;
      const t = clientXToTime(e.clientX);
      if (dragging === "start") {
        setSelStart(() => {
          const end = selEnd ?? t;
          if (t > end) {
            setSelEnd(t);
            return end;
          }
          return t;
        });
      } else if (dragging === "end") {
        setSelEnd(() => {
          const start = selStart ?? t;
          if (t < start) {
            setSelStart(t);
            return start;
          }
          return t;
        });
      }
    };
    const onUp = () => setDragging(null);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [dragging, selStart, selEnd, duration]);

  // Close dropdowns when clicking outside or pressing Escape
  useEffect(() => {
    const onDocClick = (e) => {
      if (!isModalOpen) return;
      if (tagComboRef.current && !tagComboRef.current.contains(e.target)) setTagMenuOpen(false);
      if (modComboRef.current && !modComboRef.current.contains(e.target)) setModMenuOpen(false);
      if (downComboRef.current && !downComboRef.current.contains(e.target)) setDownMenuOpen(false);
    };
    const onEsc = (e) => {
      if (e.key === "Escape") {
        setTagMenuOpen(false);
        setModMenuOpen(false);
        setDownMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onEsc);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onEsc);
    };
  }, [isModalOpen]);

  const pct = (t) => (duration > 0 ? (t / duration) * 100 : 0);
  const hasSelection = selStart != null && selEnd != null && duration > 0;
  const hasStart = selStart != null && duration > 0;
  const hasEnd = selEnd != null && duration > 0;
  const rangeL = hasStart ? (hasEnd ? Math.min(selStart, selEnd) : selStart) : 0;
  const rangeR = hasSelection ? Math.max(selStart, selEnd) : 0;

  // CSV schema/start-time parsing supports:
  // - mm:ss
  // - mm:ss.hh / mm:ss.hhh
  // - legacy m.ss (where "2.5" means 2:50)
  // - packed mmss (e.g. 136 => 1:36)
  const parseSchemaTime = (raw) => {
    if (raw == null) return null;
    const s = String(raw).trim();
    if (s === "") return null;

    const parseSecondsWithFraction = (value) => {
      const m = value.match(/^(\d+)(?:\.(\d{1,3}))?$/);
      if (!m) return null;
      const whole = Number(m[1]);
      if (!Number.isFinite(whole)) return null;
      let frac = 0;
      if (m[2]) {
        const scale = 10 ** m[2].length;
        frac = Number(m[2]) / scale;
      }
      return whole + frac;
    };

    // mm:ss(.ff) or hh:mm:ss(.ff)
    if (s.includes(":")) {
      const parts = s.split(":").map((p) => p.trim());
      if (parts.length !== 2 && parts.length !== 3) return null;

      const sec = parseSecondsWithFraction(parts[parts.length - 1]);
      if (sec == null || sec < 0 || sec >= 60) return null;

      const mins = Number(parts[parts.length - 2]);
      if (!Number.isFinite(mins) || mins < 0 || mins >= 60) return null;

      let hrs = 0;
      if (parts.length === 3) {
        hrs = Number(parts[0]);
        if (!Number.isFinite(hrs) || hrs < 0) return null;
      }
      return hrs * 3600 + mins * 60 + sec;
    }

    // Legacy m.ss or mm.ss format (base-60 seconds, not decimal seconds)
    const legacy = s.match(/^(\d+)\.(\d{1,2})$/);
    if (legacy) {
      const minutes = Number(legacy[1]);
      let seconds = Number(legacy[2]);
      if (!Number.isFinite(minutes) || !Number.isFinite(seconds)) return null;
      if (legacy[2].length === 1) seconds *= 10;
      if (seconds < 0 || seconds > 59) return null;
      return minutes * 60 + seconds;
    }

    // Packed mmss
    if (/^\d{3,4}$/.test(s)) {
      const n = Number(s);
      const minutes = Math.floor(n / 100);
      const seconds = n % 100;
      if (seconds > 59) return null;
      return minutes * 60 + seconds;
    }

    // Plain seconds (integer/decimal)
    if (/^\d+(\.\d+)?$/.test(s)) {
      const seconds = Number(s);
      return Number.isFinite(seconds) ? seconds : null;
    }

    return null;
  };

  const parseCSVLine = (line) => {
    const out = [];
    let cur = "";
    let inQ = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQ && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQ = !inQ;
        }
      } else if (ch === "," && !inQ) {
        out.push(cur);
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out.map((cell) => cell.trim());
  };

  const readCsvMeta = (text, fallbackTitle = "") => {
    const lines = text.replace(/\r\n?/g, "\n").split("\n");
    const first = parseCSVLine(lines[0] || "");
    const title = (first[0] || fallbackTitle).trim();

    const extractField = (label) => {
      const row = lines.find((line) => {
        const cols = parseCSVLine(line);
        return (cols[0] || "").trim().toUpperCase() === label;
      });
      if (!row) return "";
      const cols = parseCSVLine(row);
      return (cols[1] || "").trim();
    };

    return {
      title,
      link: extractField("LINK -"),
      start: extractField("START"),
      end: extractField("END"),
    };
  };

  // Load schema file
  const handleSchemaFile = async (file) => {
    if (!file) return;
    const text = await file.text();

    // Clear current rows before importing a new CSV
    window.dispatchEvent(new CustomEvent("vp:clear-annotations"));

    const lines = text.replace(/\r\n?/g, "\n").split("\n");
    const meta = readCsvMeta(text, "Manual Annotation");
    window.dispatchEvent(new CustomEvent("vp:set-schema-meta", { detail: meta }));

    const headerRowIdx = lines.findIndex((line) => {
      const row = parseCSVLine(line).map((h) => h.toLowerCase());
      return row.includes("tagname") && row.includes("starttime") && row.includes("endtime");
    });
    if (headerRowIdx === -1) {
      console.warn("CSV missing required headers: TagName, StartTime, EndTime, Modifiers");
      return;
    }

    const header = parseCSVLine(lines[headerRowIdx]).map((h) => h.toLowerCase());
    const idxTag = header.indexOf("tagname");
    const idxStart = header.indexOf("starttime");
    const idxEnd = header.indexOf("endtime");
    const idxMod = header.indexOf("modifiers");
    const idxDown = header.indexOf("down");

    if (idxTag === -1 || idxStart === -1 || idxEnd === -1 || idxMod === -1) {
      console.warn("CSV missing required headers: TagName, StartTime, EndTime, Modifiers");
      return;
    }

    for (let i = headerRowIdx + 1; i < lines.length; i++) {
      const cols = parseCSVLine(lines[i]);
      if (!cols.length) continue;
      const tag = (cols[idxTag] ?? "").trim();
      const startStr = cols[idxStart];
      const endStr = cols[idxEnd];
      const mod = (cols[idxMod] ?? "").trim();
      const down = (cols[idxDown] ?? "").trim();

      const startSec = parseSchemaTime(startStr);
      const endSec = parseSchemaTime(endStr);

      if (!tag || startSec == null || !isFinite(startSec)) continue;

      const detail = {
        start: startSec,
        end: endSec != null && isFinite(endSec) ? endSec : startSec,
        tag,
        modifier: mod,
        down,
      };

      window.dispatchEvent(new CustomEvent("vp:add-annotation", { detail }));
    }

    // Notify parent for header pill
    onSchemaLoaded?.(file.name);
  };

  // -------------------- START TIMES CSV PARSER ----------------------
  const handleStartTimesFile = async (file) => {
    if (!file) return;

    const text = await file.text();
    const lines = text.replace(/\r\n?/g, "\n").split("\n");
    const meta = readCsvMeta(text, "start times");
    window.dispatchEvent(new CustomEvent("vp:set-start-times-meta", { detail: meta }));

    const cleaned = lines.map((line) => {
      const cols = parseCSVLine(line);
      return (cols[0] || "").trim();
    }).filter(Boolean);

    const idx = cleaned.findIndex((line) => line.toLowerCase() === "timestamps");
    if (idx === -1) {
      console.warn("No 'Timestamps' header found in Start Times CSV");
      return;
    }

    window.dispatchEvent(new CustomEvent("vp:clear-start-times"));

    const timestampLines = cleaned.slice(idx + 1);
    for (const line of timestampLines) {
      if (!line) continue;
      const sec = parseStartTimeFormat(line);
      if (sec == null || !isFinite(sec)) continue;
      window.dispatchEvent(new CustomEvent("vp:add-start-time", { detail: { time: sec } }));
    }

    onStartTimesLoaded?.(file.name);
  };

  function parseStartTimeFormat(str) {
    return parseSchemaTime(str);
  }

  const classifyCsvFile = async (file) => {
    const text = (await file.text()).toLowerCase();
    const hasSchemaHeaders = text.includes("tagname") && text.includes("starttime") && text.includes("endtime");
    const hasStartTimesHeader = text.includes("timestamps");
    if (hasSchemaHeaders) return "schema";
    if (hasStartTimesHeader) return "start_times";
    return "unknown";
  };

  const onClickLoadData = () => dataInputRef.current?.click();
  const onDataFilesChange = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;

    let schemaCandidate = null;
    let startTimesCandidate = null;

    for (const f of files) {
      const kind = await classifyCsvFile(f);
      if (kind === "schema" && !schemaCandidate) schemaCandidate = f;
      if (kind === "start_times" && !startTimesCandidate) startTimesCandidate = f;
    }

    if (schemaCandidate) {
      setSchemaFile(schemaCandidate);
      await handleSchemaFile(schemaCandidate);
    }

    if (startTimesCandidate) {
      setStartTimesFile(startTimesCandidate);
      await handleStartTimesFile(startTimesCandidate);
    }

    const nextHasSchema = !!(schemaCandidate || schemaFile);
    const nextHasStartTimes = !!(startTimesCandidate || startTimesFile);

    if (!schemaCandidate && !startTimesCandidate) {
      pushToast("No valid CSV detected. Load a schema CSV or start times CSV.", "error");
    } else if (nextHasSchema && nextHasStartTimes) {
      pushToast("Data loaded. Ready to analyze.", "success");
    } else if (nextHasSchema) {
      pushToast("Schema loaded. Load start times CSV to continue.", "info");
    } else if (nextHasStartTimes) {
      pushToast("Start times loaded. Load schema CSV to continue.", "info");
    }
    e.target.value = "";
  };

  // Modal helpers
  const openAnnotate = () => {
    setTagInput("");
    setModifierInput("");
    setDownInput("");
    setQuickChosen(false);
    setTagMenuOpen(false);
    setModMenuOpen(false);
    setDownMenuOpen(false);
    setModalOpen(true);
  };
  const addAnnotationFromModal = () => {
    if (!hasStart || !hasEnd || !tagInput.trim() || conflict) return;
    const detail = { start: rangeL, end: rangeR, tag: tagInput.trim(), modifier: (modifierInput || "").trim(), down: (downInput || "").trim() };
    window.dispatchEvent(new CustomEvent("vp:add-annotation", { detail }));

    // advance and reset
    const p = playerRef.current;
    const delta = Math.max((Number(stepMs) || 0) / 1000, 1 / FPS);
    const nextT = clamp(rangeR + delta + 1e-4, 0, duration);
    if (p) p.currentTime(nextT);
    setCurrent(nextT);
    onTimeUpdate?.(nextT);
    clearSelection();
    setModalOpen(false);
  };

  // Conflict detection aligned to timeline quantization
  const FPS = 30;
  const frameKey = (t) => Math.round(t * FPS) / FPS;
  const EPS = 1 / FPS / 2;

  const startKey = frameKey(rangeL);
  const conflict = annSnapshot.some((a) => {
    const s = a.startKey;
    const e = a.endKey ?? a.startKey;
    const lo = Math.min(s, e);
    const hi = Math.max(s, e);
    if (startKey > lo && startKey < hi) return true;
    const nearLo = Math.abs(startKey - lo) <= EPS;
    const nearHi = Math.abs(startKey - hi) <= EPS;
    return nearLo || nearHi;
  });

  const commitTimeEdit = () => {
    const p = playerRef.current;
    if (!p) return;
    const parsed = parseTime(timeEdit);
    if (parsed == null || !isFinite(parsed)) {
      setTimeEdit(formatTime(current));
      return;
    }
    const clamped = Math.max(0, Math.min(duration || 0, parsed));
    const rounded = Math.round(clamped * 100) / 100;
    p.currentTime(rounded);
    setCurrent(rounded);
    onTimeUpdate?.(rounded);
    setTimeEdit(formatTime(rounded));
  };

  const applyAnalyzeResult = (data) => {
    pushToast(data.message || "Done.", "success");
    onAnalysisComplete?.(data);
    setAnalyzeSucceeded(true);
    setTrackedTimelineMap(data.tracked_timeline_map || null);

    if (data.heatmap_video_url) {
      setHeatmapVideoUrl(`${backendUrl}${data.heatmap_video_url}`);
    } else {
      setHeatmapVideoUrl(null);
      setShowHeatmap(false);
    }

    if (data.tracked_video_url) {
      const fullUrl = `${backendUrl}${data.tracked_video_url}`;
      setTrackedVideoUrl(fullUrl);
      setTrackedReady(false);
      setShowTracked(true);

      const p = playerRef.current;
      if (p) {
        p.src({ src: fullUrl, type: "video/mp4" });
        p.one("loadedmetadata", () => setTrackedReady(true));
        p.one("error", () => {
          pushToast("Tracked video failed to load.", "error");
          setTrackedReady(false);
          setShowTracked(false);
        });
      }
    }
  };

  const runAnalysis = async () => {
    if (analyzeInFlightRef.current) return;
    if (!schemaLoaded || analyzing || !schemaFile || !startTimesFile) return;
    try {
      analyzeInFlightRef.current = true;
      setAnalyzing(true);
      setAnalyzeProgress(0);
      setAnalyzeSucceeded(false);
      setConvergenceOpen(false);
      setConvergenceData(null);
      pushToast("Processing video (this may take several minutes)", "info", 4500);

      const formData = new FormData();
      formData.append("file", schemaFile, schemaFile.name);
      formData.append("filename", schemaFile.name);
      if (startTimesFile) {
        formData.append("start_times", startTimesFile, startTimesFile.name);
      }

      const res = await fetch(`${backendUrl}/analyze`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }

      const start = await res.json();
      if (start.cache_hit) {
        setAnalyzeProgress(100);
        applyAnalyzeResult(start);
        return;
      }
      if (!start.job_id) {
        throw new Error("Analyze did not return a job_id");
      }

      while (true) {
        await new Promise((r) => setTimeout(r, 10000));
        const stRes = await fetch(`${backendUrl}/analyze/status/${start.job_id}`);
        if (!stRes.ok) {
          const text = await stRes.text();
          throw new Error(`HTTP ${stRes.status}: ${text}`);
        }
        const st = await stRes.json();
        if (typeof st.percent === "number") setAnalyzeProgress(st.percent);
        if (st.status === "done") {
          applyAnalyzeResult(st.result);
          break;
        }
        if (st.status === "error") {
          throw new Error(st.error || st.message || "Analysis failed");
        }
      }
    } catch (err) {
      console.error(err);
      pushToast(err?.message || "Analysis failed (see console).", "error");
    } finally {
      setAnalyzing(false);
      setAnalyzeProgress(null);
      analyzeInFlightRef.current = false;
    }
  };

  const runConvergence = async () => {
    if (convergenceInFlightRef.current) return;
    if (!analyzeSucceeded || convergenceLoading) return;
    try {
      convergenceInFlightRef.current = true;
      setConvergenceLoading(true);

      const res = await fetch(`${backendUrl}/convergence`, { method: "POST" });
      const data = await res.json();
      if (!res.ok || data.ok === false) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }

      setConvergenceData(data);
      setConvergenceOpen(true);
      setConvergenceMinimized(false);
      pushToast("Convergence analysis complete.", "success");
    } catch (err) {
      console.error(err);
      pushToast(err.message || "Convergence analysis failed (see console).", "error");
    } finally {
      setConvergenceLoading(false);
      convergenceInFlightRef.current = false;
    }
  };

  const toggleTrackedVideo = () => {
    const p = playerRef.current;
    if (!p) return;

    if (showTracked) {
      // Switch back to original
      p.src(isYT ? { src, type: "video/youtube" } : { src, type: "video/mp4" });
      setShowTracked(false);
    } else if (trackedVideoUrl) {
      // Switch to tracked
      setTrackedReady(false);
      p.src({ src: trackedVideoUrl, type: "video/mp4" });
      p.one("loadedmetadata", () => setTrackedReady(true));
      p.one("error", () => {
        pushToast("Tracked video failed to load.", "error");
        setTrackedReady(false);
        setShowTracked(false);
      });
      setShowTracked(true);
    }
  };

  const toggleHeatmapWindow = () => {
    if (!heatmapVideoUrl) return;
    if (!showTracked) {
      pushToast("Switch to tracked video first to open heatmap.", "info");
      return;
    }
    if (showHeatmap) {
      setShowHeatmap(false);
      return;
    }
    setHeatmapPos(getDefaultHeatmapPos("right"));
    setShowHeatmap(true);
  };
  // =================== RENDER ===================

  if (!hasSource) return null;

  return (
    <section className="vp" ref={playerSectionRef}>
      {/* Player */}

      <div className="vp__videowrap" style={{ position: "relative" }}>
        <video ref={videoElRef} className="video-js vjs-default-skin vp__videojs" playsInline />
        {!!toasts.length && (
          <div className="vp__toasts" role="status" aria-live="polite">
            {toasts.map((toast) => (
              <div key={toast.id} className={`vp__toast vp__toast--${toast.variant}`}>
                <span>{toast.message}</span>
                <button type="button" className="vp__toastClose" onClick={() => dismissToast(toast.id)} aria-label="Dismiss notification">
                  <MdClose size={14} />
                </button>
              </div>
            ))}
          </div>
        )}
        {showTracked && !trackedReady && (
          <div style={{
            position: "absolute", inset: 0,
            background: "rgba(0,0,0,0.6)",
            display: "grid", placeItems: "center",
            color: "var(--muted)", fontSize: 14, zIndex: 5,
            borderRadius: 10,
          }}>
            Loading tracked video…
          </div>
        )}
      </div>

      {/* Toolbar */}
      <div className="vp__controls">
        <div className="vp__toolbar">
          <div className="vp__toolbarLeft">
            <div className="vp__time">
              <input
                className="mono"
                value={timeEdit}
                onChange={(e) => setTimeEdit(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    commitTimeEdit();
                  }
                  if (e.key === "Escape") {
                    setTimeEdit(formatTime(current));
                  }
                }}
                onBlur={() => setTimeEdit(formatTime(current))}
                aria-label="Current time (editable)"
                style={{ width: 84, padding: "2px 6px", borderRadius: 6, border: "1px solid var(--line)", background: "#0f1420", color: "var(--text)" }}
                inputMode="numeric"
                placeholder="mm:ss.hh"
              />
              <span className="vp__timeSep">/</span>
              <span className="vp__timeTotal mono">{formatTime(duration)}</span>
            </div>
            <div className="vp__timeActions">
              {trackedVideoUrl && (
                <button
                  className={`src__btn ${showTracked ? "src__btn--active" : ""}`}
                  type="button"
                  onClick={toggleTrackedVideo}
                  disabled={analyzing}
                  title={showTracked ? "Switch to original video" : "Switch to tracked video"}
                >
                  {showTracked ? "Original" : "Tracked"}
                </button>
              )}
              {heatmapVideoUrl && (
                <button
                  className={`src__btn ${showHeatmap ? "src__btn--active" : ""}`}
                  type="button"
                  onClick={toggleHeatmapWindow}
                  disabled={analyzing}
                  title={!showTracked ? "Switch to tracked video first" : (showHeatmap ? "Close heatmap window" : "Open heatmap window")}
                >
                  {showHeatmap ? "Close Heatmap" : "Heatmap"}
                </button>
              )}
            </div>
          </div>

          <div className="vp__btnGroup" role="group" aria-label="Playback" style={{ justifySelf: "center" }}>
            <button title="Frame Back (,)" onClick={() => step(-1)} aria-label="Frame Back">
              <MdSkipPrevious size={22} />
            </button>
            <button title={isPlaying ? "Pause (Space)" : "Play (Space)"} onClick={togglePlay} aria-label={isPlaying ? "Pause" : "Play"}>
              {isPlaying ? <MdPause size={22} /> : <MdPlayArrow size={22} />}
            </button>
            <button title="Frame Forward (.)" onClick={() => step(1)} aria-label="Frame Forward">
              <MdSkipNext size={22} />
            </button>
          </div>

          <div className="vp__toolbarRight">
            <div className="vp__actionButtons">
              <button
                className="src__btn"
                type="button"
                onClick={() => {
                  window.dispatchEvent(new CustomEvent("vp:add-start-time", {
                    detail: { time: current }
                  }));
                }}
              >
                Add Start Time
              </button>

              <input
                ref={dataInputRef}
                type="file"
                accept=".csv,text/csv"
                multiple
                hidden
                onChange={onDataFilesChange}
              />
              <button className="src__btn" type="button" onClick={onClickLoadData} title="Load schema and start times CSVs together">
                Load Data
              </button>

              <button
                className="src__btn src__btn--analyze"
                type="button"
                onClick={runAnalysis}
                disabled={!schemaLoaded || !schemaFile || !startTimesFile || analyzing}
                title={!schemaFile || !startTimesFile ? "Load Data (schema + start times) first" : analyzing ? "Analyzing…" : "Analyze"}
              >
                {analyzing
                  ? (analyzeProgress != null ? `Analyzing… ${analyzeProgress}%` : "Analyzing…")
                  : "Analyze"}
              </button>

              <button
                className="src__btn"
                type="button"
                onClick={runConvergence}
                disabled={!analyzeSucceeded || analyzing || convergenceLoading}
                title={!analyzeSucceeded ? "Run Analyze first" : convergenceLoading ? "Computing convergence…" : "Run convergence-angle analysis (RUN.md Step 2)"}
              >
                {convergenceLoading ? "Convergence…" : "Convergence"}
              </button>
            </div>

          </div>
        </div>
        {/* Scrubber + overlay */}
        <div className="vp__slider">
          <div className="vp__scrubwrap" ref={sliderWrapRef}>
            <input type="range" min={0} max={duration || 0} step={0.001} value={current} onChange={onScrub} className="vp__scrub" />
            <div className="vp__rangeOverlay" onMouseDown={onOverlayMouseDown} title="Shift+Drag to select a time range. Click to move playhead.">
              {hasSelection && (
                <div className="vp__rangeBar" style={{ left: `${pct(Math.min(selStart, selEnd))}%`, width: `${Math.max(0, pct(Math.max(selStart, selEnd)) - pct(Math.min(selStart, selEnd)))}%` }} />
              )}
              {selStart != null && (
                <div className={`vp__handle vp__handle--start ${dragging === "start" ? "is-dragging" : ""}`} style={{ left: `${pct(selStart)}%` }} onMouseDown={onStartHandleMouseDown} />
              )}
              {selEnd != null && (
                <div className={`vp__handle vp__handle--end ${dragging === "end" ? "is-dragging" : ""}`} style={{ left: `${pct(selEnd)}%` }} onMouseDown={onEndHandleMouseDown} />
              )}
            </div>
          </div>
        </div>

        {/* Range row — left-aligned chips + Annotate */}
        <div className="vp__rangeRow">
          {hasStart ? (
            <div className="vp__chips">
              <button
                type="button"
                className="chip chip--clickable"
                onClick={() => {
                  playerRef.current?.currentTime(rangeL);
                  setCurrent(rangeL);
                }}
                title="Jump to Start"
              >
                Start {formatTime(rangeL)}
              </button>
              <button
                type="button"
                className={`chip ${hasEnd ? "chip--clickable" : "chip--disabled"}`}
                onClick={() => {
                  if (!hasEnd) return;
                  playerRef.current?.currentTime(rangeR);
                  setCurrent(rangeR);
                }}
                title={hasEnd ? "Jump to End" : "Set End (])"}
                disabled={!hasEnd}
              >
                {hasEnd ? `End ${formatTime(rangeR)}` : "End --:--.--"}
              </button>
              <button className={`chip ${hasEnd ? "chip--clickable" : "chip--disabled"}`} type="button" disabled={!hasEnd} onClick={openAnnotate} title={hasEnd ? "Annotate range" : "Set End (])"}>
                Annotate
              </button>
              <button className="chipBtn chipBtn--danger" title="Clear range" onClick={clearSelection}>
                <MdClose size={18} />
              </button>
            </div>
          ) : (
            <div className="vp__hint mono">
              Tip: <kbd>Shift</kbd> + drag to select a range. Use <kbd>[</kbd> and <kbd>]</kbd> to set Start/End.
            </div>
          )}

          <details className="vp__adv">
            <summary>Advanced</summary>
            <label className="vp__stepLabel">
              Step (ms): <input type="number" min="1" step="1" value={stepMs} onChange={(e) => setStepMs(e.target.value)} className="step-input" />
            </label>
            <span className="hint">33.33 ≈ 30fps · 16.67 ≈ 60fps</span>
          </details>
        </div>
      </div>

      {showHeatmap && heatmapVideoUrl && (
        <div
          ref={heatmapWindowRef}
          className="vp__heatmapWindow"
          style={{ left: heatmapPos.left, top: heatmapPos.top, width: heatmapSize.width, height: heatmapSize.height }}
        >
          <div className="vp__heatmapHeader" onMouseDown={onHeatmapDragStart}>
            <div className="vp__heatmapTitleWrap">
              <span className="vp__heatmapTitle">Player Heatmap</span>
              <span className="vp__heatmapBadge">Synced</span>
            </div>
            <button
              type="button"
              className="vp__heatmapClose"
              onClick={() => setShowHeatmap(false)}
              aria-label="Close heatmap window"
              title="Close"
            >
              <MdClose size={14} />
            </button>
          </div>
          <video
            ref={heatmapVideoRef}
            className="vp__heatmapVideo"
            src={heatmapVideoUrl}
            muted
            playsInline
            preload="auto"
            onLoadedMetadata={() => {
              const hv = heatmapVideoRef.current;
              if (!hv) return;
              try {
                hv.currentTime = Math.max(0, current);
              } catch { }
              if (isPlaying) hv.play().catch(() => { });
            }}
          />
          <div className="vp__heatmapResize vp__heatmapResize--nw" onMouseDown={(e) => onHeatmapResizeStart(e, "nw")} />
          <div className="vp__heatmapResize vp__heatmapResize--ne" onMouseDown={(e) => onHeatmapResizeStart(e, "ne")} />
          <div className="vp__heatmapResize vp__heatmapResize--sw" onMouseDown={(e) => onHeatmapResizeStart(e, "sw")} />
          <div className="vp__heatmapResize vp__heatmapResize--se" onMouseDown={(e) => onHeatmapResizeStart(e, "se")} />
        </div>
      )}

      {convergenceOpen && convergenceData && (
        <div className="vp__convWindow">
          <div className="vp__convHeader">
            <div className="vp__heatmapTitleWrap">
              <span className="vp__heatmapTitle">Convergence Analysis</span>
              {convergenceData.game_approach_direction && (
                <span className="vp__heatmapBadge">{convergenceData.game_approach_direction}</span>
              )}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className="vp__heatmapClose"
                onClick={() => setConvergenceMinimized((m) => !m)}
                aria-label={convergenceMinimized ? "Restore convergence window" : "Minimize convergence window"}
                title={convergenceMinimized ? "Restore" : "Minimize"}
              >
                {convergenceMinimized ? "▢" : "–"}
              </button>
              <button
                type="button"
                className="vp__heatmapClose"
                onClick={() => setConvergenceOpen(false)}
                aria-label="Close convergence window"
                title="Close"
              >
                <MdClose size={14} />
              </button>
            </div>
          </div>
          {!convergenceMinimized && (
            <div className="vp__convBody">
              <table className="vp__convTable">
                <thead>
                  <tr>
                    <th>Play ID</th>
                    <th>Mean Angle</th>
                    <th>Approach</th>
                    <th>Sample Windows</th>
                  </tr>
                </thead>
                <tbody>
                  {convergenceData.per_play.map((row) => (
                    <tr key={row.play_id}>
                      <td>{row.play_id}</td>
                      <td>{row.mean_angle_deg != null ? `${row.mean_angle_deg}°` : "—"}</td>
                      <td>{row.approach_direction ?? "—"}</td>
                      <td>{row.sample_windows}</td>
                    </tr>
                  ))}
                </tbody>
                <tfoot>
                  <tr>
                    <td><strong>Game Average</strong></td>
                    <td><strong>{convergenceData.game_average_angle_deg != null ? `${convergenceData.game_average_angle_deg}°` : "—"}</strong></td>
                    <td><strong>{convergenceData.game_approach_direction ?? "—"}</strong></td>
                    <td><strong>{convergenceData.sample_windows}</strong></td>
                  </tr>
                </tfoot>
              </table>
              <div className="vp__convLinks">
                <a href={`${backendUrl}${convergenceData.ratt_csv_url}`} target="_blank" rel="noreferrer">Download RATT CSV</a>
                <a href={`${backendUrl}${convergenceData.combined_csv_url}`} target="_blank" rel="noreferrer">Download Combined CSV</a>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Annotate Modal */}
      {isModalOpen && (
        <div className="modalOverlay" onMouseDown={(e) => { if (e.target.classList.contains("modalOverlay")) setModalOpen(false); }} style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.5)", display: "grid", placeItems: "center", zIndex: 1000 }}>
          <div className="modalCard modalCard--fit" role="dialog" aria-modal="true" aria-labelledby="annTitle" style={{ background: "var(--panel)", border: "1px solid var(--line)", borderRadius: 12, padding: 16, position: "relative" }}>
            <button onClick={() => setModalOpen(false)} title="Close" aria-label="Close" style={{ position: "absolute", top: 8, right: 8, background: "#4a2b2b", color: "#ffb3b3", border: "1px solid #5a3434", borderRadius: 8, width: 32, height: 32, display: "grid", placeItems: "center", cursor: "pointer" }}>
              <MdClose size={18} />
            </button>
            <h3 id="annTitle" style={{ margin: "0 0 12px 0", fontSize: 16 }}>Create Annotation</h3>

            {/* Quick tags */}
            <div className="annQuick">
              <button className="src__btn" onClick={() => { setTagInput("SPIN"); setQuickChosen(true); }} disabled={quickChosen || conflict}>+ Spin (S)</button>
              <button className="src__btn" onClick={() => { setTagInput("JUKE"); setQuickChosen(true); }} disabled={quickChosen || conflict}>+ Juke (J)</button>
              <button className="src__btn" onClick={() => { setTagInput("TACKLE"); setQuickChosen(true); }} disabled={quickChosen || conflict}>+ Tackle (T)</button>
              <button className="src__btn" onClick={() => { setTagInput(""); setQuickChosen(true); }} disabled={quickChosen || conflict}>+ Custom Action</button>
            </div>

            {/* Times inline */}
            <div style={{ display: "flex", gap: 16, alignItems: "center", marginBottom: 12, color: "var(--muted)", fontSize: 13 }}>
              <div>
                Start: <span className="mono" style={{ color: "var(--text)" }}>{formatTime(rangeL)}</span>
              </div>
              <div>
                End: <span className="mono" style={{ color: "var(--text)" }}>{formatTime(rangeR)}</span>
              </div>
            </div>

            {/* Fields (stacked) */}
            <div className="annFieldsStack">
              <label className="annField">
                <span className="annField__label">Tag name</span>
                <div className="combo" ref={tagComboRef}>
                  <input type="text" className="src__input combo__input" value={tagInput} onChange={(e) => setTagInput(e.target.value)} placeholder="SPIN / JUKE / TACKLE / custom…" disabled={conflict} aria-label="Tag name" />
                  <button type="button" className="combo__btn" onClick={() => setTagMenuOpen((v) => !v)} aria-haspopup="listbox" aria-expanded={tagMenuOpen} disabled={conflict}>
                    <MdArrowDropDown size={18} />
                  </button>
                  {tagMenuOpen && (
                    <div className="combo__menu" role="listbox">
                      {TAG_OPTIONS.map((opt) => (
                        <button key={opt} type="button" className="combo__option" onClick={() => { setTagInput(opt); setTagMenuOpen(false); }}>
                          {opt}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </label>

              <label className="annField">
                <span className="annField__label">Modifier</span>
                <div className="combo" ref={modComboRef}>
                  <input type="text" className="src__input combo__input" value={modifierInput} onChange={(e) => setModifierInput(e.target.value)} placeholder="Optional details" disabled={conflict} aria-label="Modifier" />
                  <button type="button" className="combo__btn" onClick={() => setModMenuOpen((v) => !v)} aria-haspopup="listbox" aria-expanded={modMenuOpen} disabled={conflict}>
                    <MdArrowDropDown size={18} />
                  </button>
                  {modMenuOpen && (
                    <div className="combo__menu" role="listbox">
                      {MODIFIER_OPTIONS.map((opt) => (
                        <button key={opt} type="button" className="combo__option" onClick={() => { setModifierInput(opt); setModMenuOpen(false); }}>
                          {opt}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </label>

              <label className="annField">
                <span className="annField__label">Down</span>
                <div className="combo" ref={downComboRef}>
                  <input type="text" className="src__input combo__input" value={downInput} onChange={(e) => setDownInput(e.target.value)} placeholder="1 / 2 / 3 / 4" disabled={conflict} aria-label="Down" inputMode="numeric" />
                  <button type="button" className="combo__btn" onClick={() => setDownMenuOpen((v) => !v)} aria-haspopup="listbox" aria-expanded={downMenuOpen} disabled={conflict}>
                    <MdArrowDropDown size={18} />
                  </button>
                  {downMenuOpen && (
                    <div className="combo__menu" role="listbox">
                      {[1, 2, 3, 4].map((opt) => (
                        <button key={opt} type="button" className="combo__option" onClick={() => { setDownInput(String(opt)); setDownMenuOpen(false); }}>
                          {opt}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </label>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 8, justifyContent: "space-between" }}>
              {conflict && <div style={{ color: "#ffb3b3" }}>Annotation already exists for given start time.</div>}
              <div style={{ marginLeft: "auto", display: "flex", gap: 8 }}>
                <button className="src__btn" onClick={() => setModalOpen(false)}>Cancel</button>
                <button className="src__btn" onClick={addAnnotationFromModal} disabled={!hasEnd || !hasStart || !tagInput.trim() || conflict} title={!tagInput.trim() ? "Enter a tag name" : "Add annotation"}>+ Add</button>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
