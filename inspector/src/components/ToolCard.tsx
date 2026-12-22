import { useState } from "react";
import type { RunletEvent } from "../types";
import { classNames, formatDuration, timeOfDay, toolData, toolOutputText, toolSummary } from "../format";
import { Icon, type IconName } from "./Icon";

interface ToolCardProps {
  event: RunletEvent;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
}

function toolIconName(name: string): IconName {
  if (name === "bash") return "terminal";
  if (name === "ask_user") return "help";
  return "file";
}

export function ToolCard({ event, selected, onSelect }: ToolCardProps) {
  const data = toolData(event);
  const status = String(data.status ?? "running");
  const name = String(data.name ?? "tool");
  const callId = String(data.call_id ?? "");
  const summary = toolSummary(name, data.input);
  const tone = status === "ok" ? "ok" : status === "running" ? "active" : status === "rejected" ? "warn" : "danger";
  const [expanded, setExpanded] = useState(status === "error" || status === "running");
  const output = toolOutputText(data.output);
  const outputError = Boolean(data.output && typeof data.output === "object" && (data.output as Record<string, unknown>).is_error);
  const inputJson = data.input === undefined ? "" : JSON.stringify(data.input, null, 2);
  const isTerminal = status !== "running";

  return (
    <div
      className={classNames("event-card tool-card", selected && "is-selected", `tool-${tone}`)}
      onClick={() => onSelect(event)}
    >
      <div className="tool-head">
        <button
          type="button"
          className="tool-toggle"
          onClick={(clickEvent) => {
            clickEvent.stopPropagation();
            setExpanded((current) => !current);
          }}
          aria-label={expanded ? "Collapse tool call" : "Expand tool call"}
        >
          <Icon name="chevron" size={12} className={classNames("chevron", expanded && "is-open")} />
        </button>
        <span className={classNames("tool-icon", `tone-${tone}`)}>
          <Icon name={toolIconName(name)} size={13} />
        </span>
        <span className="tool-name">{name}</span>
        {summary && <span className="tool-summary" title={summary}>{summary}</span>}
        <span className="tool-head-right">
          {data.duration_ms != null && isTerminal && (
            <span className="tool-duration">{formatDuration(data.duration_ms)}</span>
          )}
          <span className={classNames("status-chip", `tone-${tone}`)}>
            {status === "running" && <span className="spinner" aria-hidden="true" />}
            {status}
          </span>
        </span>
      </div>
      {expanded && (
        <div className="tool-body">
          {inputJson && (
            <div className="code-section">
              <div className="code-label">input</div>
              <pre className="code-block">{inputJson}</pre>
            </div>
          )}
          {isTerminal && (
            <div className="code-section">
              <div className="code-label">
                output
                {outputError && <span className="error-type">error</span>}
              </div>
              <pre className="code-block output-block">{output || "(empty)"}</pre>
            </div>
          )}
        </div>
      )}
      {(callId || event.at) && (
        <div className="event-foot">
          {callId && <code>{callId}</code>}
          {event.at && <span>{timeOfDay(event.at)}</span>}
        </div>
      )}
    </div>
  );
}
