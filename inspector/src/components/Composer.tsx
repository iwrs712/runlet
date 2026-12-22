import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";

interface ComposerProps {
  state: string;
  disabled: boolean;
  onSend: (text: string) => Promise<boolean>;
}

function modeFor(state: string): { action: string; placeholder: string; hint: string } {
  if (state === "running") {
    return {
      action: "Steer",
      placeholder: "Steer the running turn — read before the next model round…",
      hint: "The turn is running; messages join it instead of starting a new turn.",
    };
  }
  if (state === "awaiting_input") {
    return {
      action: "Answer",
      placeholder: "Answer the agent's question to resume the parked tool call…",
      hint: "The turn is parked on a question; an answer resumes the same tool call.",
    };
  }
  return {
    action: "Send turn",
    placeholder: "Send a message to the agent…",
    hint: "Admission writes turn.started; the runner starts on this server.",
  };
}

export function Composer({ state, disabled, onSend }: ComposerProps) {
  const [value, setValue] = useState("");
  const [sending, setSending] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const mode = modeFor(state);

  useEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 180)}px`;
  }, [value]);

  const submit = async () => {
    const text = value.trim();
    if (!text || sending || disabled) return;
    setSending(true);
    try {
      const ok = await onSend(text);
      if (ok) setValue("");
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
              event.preventDefault();
              void submit();
            }
          }}
          placeholder={mode.placeholder}
          rows={2}
          disabled={disabled}
          aria-label="Message the agent"
        />
        <button
          type="button"
          className="button primary send-button"
          onClick={() => void submit()}
          disabled={disabled || sending || !value.trim()}
        >
          <Icon name="send" size={13} />
          {sending ? "Sending…" : mode.action}
        </button>
      </div>
      <div className="composer-hint">
        <span>⌘↵ {mode.action.toLowerCase()}</span>
        <span className="meta-sep">·</span>
        <span>{mode.hint}</span>
      </div>
    </div>
  );
}
