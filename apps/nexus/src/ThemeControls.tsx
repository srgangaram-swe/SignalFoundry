import { memo, useState, useSyncExternalStore } from "react";
import "./theme.css";

const modes = [
  ["Dark", "dark", "M20 15A9 9 0 0 1 9 4a8.5 8.5 0 1 0 11 11Z"],
  [
    "Light",
    "light",
    "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
  ],
  ["Matrix", "matrix", "M4 4v5m0 4v1m5-7v9m0 4v1M15 3v1m0 4v4m0 4v2m5-13v8"],
] as const;
export type Theme = (typeof modes)[number][1];

function listen(notify: () => void) {
  document.addEventListener("visibilitychange", notify);
  return () => {
    document.removeEventListener("visibilitychange", notify);
  };
}

// Each of three small tiles repeats across the viewport. Only their transforms
// move. No per-frame React updates, network assets or workstation input.
const Rain = memo(function Rain({ paused }: { paused: boolean }) {
  const hidden = useSyncExternalStore(listen, () => document.hidden);
  const alphabet = "01Z≡324A7K5|1+<0=9:2Σ/1B80";
  return (
    <div
      className="matrix-rain"
      aria-hidden="true"
      data-paused={paused || hidden}
    >
      {[0, 1, 2].map((layer) => {
        const tile = "rain-" + String(layer);
        return (
          <svg key={tile} width="100%" focusable="false">
            <defs>
              <linearGradient id={tile + "-fade"} x2="0%" y2="100%">
                <stop stopColor="#0b362b" />
                <stop offset=".78" stopColor="#29cb74" />
                <stop offset="1" stopColor="#b7ffdb" />
              </linearGradient>
              <pattern
                id={tile}
                patternUnits="userSpaceOnUse"
                width="336"
                height="448"
                y={137 * layer}
              >
                {Array.from({ length: 7 }, (_, i) => {
                  const length = 11 + ((7 * i + layer) % 10);
                  const rows = Array.from({ length }, (_, j) => j);
                  return (
                    <text
                      key={i}
                      x={rows.map(() => 8 + 48 * i + 16 * layer).join(" ")}
                      y={rows
                        .map((j) => 14 + ((i * 67 + layer * 31) % 99) + j * 16)
                        .join(" ")}
                      textAnchor="middle"
                      fill={"url(#" + tile + "-fade)"}
                    >
                      {rows
                        .map(
                          (j) =>
                            alphabet[
                              (i * 5 + j * (layer + 3) + j * j + layer * 7) %
                                alphabet.length
                            ],
                        )
                        .join("")}
                    </text>
                  );
                })}
              </pattern>
            </defs>
            <rect width="100%" height="100%" fill={"url(#" + tile + ")"} />
          </svg>
        );
      })}
    </div>
  );
});

/** Appearance is transient and independent of the research workflow. */
export function ThemeControls({
  theme,
  select,
}: {
  theme: Theme;
  select: (theme: Theme) => void;
}) {
  const [paused, pause] = useState(false);
  const action = paused ? "Resume rain" : "Pause rain";
  return (
    <>
      {theme === "matrix" && <Rain paused={paused} />}
      <div role="group" aria-label="Appearance" className="themes">
        {modes.map(([name, mode, icon]) => (
          <button
            key={mode}
            aria-pressed={mode === theme}
            aria-label={name + " theme"}
            onClick={() => {
              select(mode);
            }}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d={icon} />
            </svg>
            {name}
          </button>
        ))}
        {theme === "matrix" && (
          <button
            className="rain-control"
            aria-label={action}
            title={action}
            onClick={() => {
              pause(!paused);
            }}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d={paused ? "M7 4v16l12-8Z" : "M8 5v14m8-14v14"} />
            </svg>
          </button>
        )}
      </div>
    </>
  );
}
