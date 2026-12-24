import { useEffect, useState, type RefObject } from "react";
import type { Observation, Report } from "./types";

type Box = Observation["bbox"];

/** The box at any moment, blended between the two nearest sightings so it never blinks. */
export function boxAt(rows: Observation[], time: number, hold = 1): Box | null {
  const next = rows.findIndex((o) => o.timestamp > time);
  const after = next === -1 ? undefined : rows[next];
  const before = next === -1 ? rows[rows.length - 1] : rows[next - 1];
  if (!before || !after) {
    const edge = before ?? after;
    return edge && Math.abs(edge.timestamp - time) <= hold ? edge.bbox : null;
  }
  const share =
    (time - before.timestamp) / (after.timestamp - before.timestamp);
  return before.bbox.map(
    (v, i) => v + ((after.bbox[i] ?? v) - v) * share,
  ) as Box;
}

export function CauseHighlight({
  report: r,
  time: reported,
  player,
}: {
  report: Report;
  time: number;
  /** Set while playing: the browser reports time only ~4 times a second, so follow every frame. */
  player?: RefObject<HTMLVideoElement | null>;
}) {
  const [live, setLive] = useState(0);
  useEffect(() => {
    if (!player) return;
    let frame = requestAnimationFrame(function follow() {
      if (player.current) setLive(player.current.currentTime);
      frame = requestAnimationFrame(follow);
    });
    return () => cancelAnimationFrame(frame);
  }, [player]);
  const time = player ? live || reported : reported;
  const track = r.tracks.find((t) => t.track_id === r.cause.suspected_track_id);
  const box = track && boxAt(track.observations, time);
  if (!box) return null;
  const [x1, y1, x2, y2] = box;
  const pad = r.video.width / 200,
    font = Math.max(16, r.video.width / 48),
    stopped = r.cause.first_relevant_timestamp;
  const label =
    stopped != null && time >= stopped
      ? `Suspected cause · stopped ${Math.floor(time - stopped)} s`
      : "Suspected cause";
  // Keep the label inside the picture when the subject is near an edge.
  const width = label.length * font * 0.56,
    x = Math.max(0, Math.min(x1 - pad, r.video.width - width)),
    y = y1 - pad > font * 1.6 ? y1 - pad - font * 1.5 : y2 + pad;
  return (
    <svg
      viewBox={`0 0 ${r.video.width} ${r.video.height}`}
      className="video-overlay"
      role="img"
      aria-label="Suspected cause highlighted"
    >
      <rect
        x={x1 - pad}
        y={y1 - pad}
        width={x2 - x1 + 2 * pad}
        height={y2 - y1 + 2 * pad}
        fill="#f03c28"
        fillOpacity="0.15"
        stroke="#f03c28"
        strokeWidth={Math.max(4, r.video.width / 260)}
        rx="4"
      />
      <rect x={x} y={y} width={width} height={font * 1.5} fill="#f03c28" />
      <text
        x={x + font * 0.4}
        y={y + font * 1.05}
        fill="#fff"
        fontSize={font}
        fontWeight="700"
      >
        {label}
      </text>
    </svg>
  );
}
