import { classNames, outcomeLabel, outcomeTone } from "../format";

export function StateBadge({
  state,
  size = "md",
  spinning = false,
}: {
  state: string;
  size?: "sm" | "md";
  spinning?: boolean;
}) {
  const tone = outcomeTone(state);
  const active = tone === "active" || spinning;
  return (
    <span className={classNames("badge", `tone-${tone}`, size === "sm" && "badge-sm")}>
      <span className={classNames("dot", active && "dot-pulse")} />
      {outcomeLabel(state)}
    </span>
  );
}
