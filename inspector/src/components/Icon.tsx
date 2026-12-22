import type { ReactNode, SVGProps } from "react";

export type IconName =
  | "plus"
  | "refresh"
  | "terminal"
  | "file"
  | "check"
  | "x"
  | "alert"
  | "chevron"
  | "stop"
  | "panel"
  | "copy"
  | "sun"
  | "moon"
  | "help"
  | "send"
  | "activity"
  | "spark";

const PATHS: Record<IconName, ReactNode> = {
  plus: <path d="M12 5v14M5 12h14" />,
  refresh: <path d="M20 11a8 8 0 1 0-2.34 6.34M20 4v7h-7" />,
  terminal: <path d="M4 6l6 6-6 6M12 18h8" />,
  file: <path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9zM14 3v6h6" />,
  check: <path d="M5 12l4 4L19 6" />,
  x: <path d="M6 6l12 12M18 6L6 18" />,
  alert: <path d="M12 4l9 16H3zM12 10v4M12 17h.01" />,
  chevron: <path d="M9 6l6 6-6 6" />,
  stop: <rect x="6" y="6" width="12" height="12" rx="2" />,
  panel: <path d="M4 5h16v14H4zM15 5v14" />,
  copy: <path d="M9 9h10v10H9zM5 15V5h10" />,
  sun: <path d="M12 4v2M12 18v2M4 12h2M18 12h2M6.3 6.3l1.4 1.4M16.3 16.3l1.4 1.4M17.7 6.3l-1.4 1.4M7.7 16.3l-1.4 1.4M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z" />,
  moon: <path d="M20 14.5A8.5 8.5 0 1 1 9.5 4 6.5 6.5 0 0 0 20 14.5z" />,
  help: <path d="M9.5 9a2.5 2.5 0 1 1 4 2c-.9.7-1.5 1.2-1.5 2.5M12 17h.01M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z" />,
  send: <path d="M21 3L10 14M21 3l-7 18-4-8-8-4z" />,
  activity: <path d="M3 12h4l3-7 4 14 3-7h4" />,
  spark: <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z" />,
};

export function Icon({
  name,
  size = 14,
  ...rest
}: { name: IconName; size?: number } & SVGProps<SVGSVGElement>) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {PATHS[name]}
    </svg>
  );
}
