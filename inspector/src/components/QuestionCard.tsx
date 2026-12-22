import { useEffect, useState } from "react";
import type { QuestionData, QuestionItem, RunletEvent } from "../types";
import { classNames, timeOfDay } from "../format";
import { Icon } from "./Icon";

interface QuestionCardProps {
  event: RunletEvent;
  active: boolean;
  selected: boolean;
  onSelect: (event: RunletEvent) => void;
  onAnswer: (text: string) => Promise<boolean>;
}

function questionsOf(data: QuestionData): QuestionItem[] {
  if (Array.isArray(data.questions) && data.questions.length > 0) {
    return data.questions.filter((item): item is QuestionItem => Boolean(item && typeof item.question === "string"));
  }
  if (typeof data.question === "string") return [{ question: data.question }];
  return [];
}

export function QuestionCard({ event, active, selected, onSelect, onAnswer }: QuestionCardProps) {
  const data = event.data as QuestionData;
  const questions = questionsOf(data);
  const kind = String(data.kind ?? "question");
  const [answer, setAnswer] = useState("");
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (!active) setAnswer("");
  }, [active]);

  const submit = async () => {
    const text = answer.trim();
    if (!text || sending || !active) return;
    setSending(true);
    try {
      const ok = await onAnswer(text);
      if (ok) setAnswer("");
    } finally {
      setSending(false);
    }
  };

  const singleOptions = questions.length === 1 && questions[0].options ? questions[0].options : [];

  return (
    <div
      className={classNames("event-card question-card", selected && "is-selected", active && "is-active")}
      onClick={() => onSelect(event)}
    >
      <div className="question-head">
        <span className="question-icon">
          <Icon name="help" size={14} />
        </span>
        <span className="question-title">Question</span>
        <span className="tag">{kind}</span>
        {active ? <span className="tag tag-warn">awaiting answer</span> : <span className="tag tag-muted">inactive</span>}
        {event.at && <span className="question-time">{timeOfDay(event.at)}</span>}
      </div>

      <div className="question-list">
        {questions.length === 0 && <div className="muted">(question payload has no text)</div>}
        {questions.map((item, index) => (
          <div className="question-item" key={`${index}-${item.question}`}>
            <div className="question-text">{item.question}</div>
            {item.options && item.options.length > 0 && (
              <div className="option-row">
                {item.options.map((option) => (
                  <button
                    key={option}
                    type="button"
                    className={classNames("option-chip", answer === option && "is-picked")}
                    disabled={!active || sending}
                    onClick={(clickEvent) => {
                      clickEvent.stopPropagation();
                      setAnswer(option);
                    }}
                  >
                    {option}
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      {active ? (
        <div className="question-answer" onClick={(clickEvent) => clickEvent.stopPropagation()}>
          <textarea
            value={answer}
            onChange={(inputEvent) => setAnswer(inputEvent.target.value)}
            onKeyDown={(keyEvent) => {
              if (keyEvent.key === "Enter" && (keyEvent.metaKey || keyEvent.ctrlKey)) {
                keyEvent.preventDefault();
                void submit();
              }
            }}
            placeholder={
              singleOptions.length > 0
                ? "Pick an option above or type a custom answer…"
                : questions.length > 1
                  ? "Answer all questions…"
                  : "Type an answer to resume the parked tool call…"
            }
            rows={2}
            disabled={sending}
          />
          <button type="button" className="button primary" onClick={() => void submit()} disabled={sending || !answer.trim()}>
            <Icon name="send" size={13} />
            {sending ? "Sending…" : "Answer & resume"}
          </button>
        </div>
      ) : (
        <div className="question-inactive-note">
          This question is no longer active (the turn was answered, cancelled, or moved on).
        </div>
      )}
    </div>
  );
}
