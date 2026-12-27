import { useEffect, useRef, useState } from 'react';
import { ArrowUp, Square } from 'lucide-react';
import { chatAPI } from '../services/api';
import Markdown from './Markdown';
import Button from './ui/Button';

const AGENT_NAMES = {
  market_analyst: 'Market analyst',
  fundamentals_analyst: 'Fundamentals analyst',
  news_analyst: 'News analyst',
  sentiment_analyst: 'Sentiment analyst',
  investment_debate: 'Bull and bear debate',
  risk_debate: 'Risk review',
  portfolio_manager: 'Portfolio manager',
};

const agentName = (id) => AGENT_NAMES[id] || id.replace(/_/g, ' ');

export default function ChatInterface({ symbol }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState('');
  const [agents, setAgents] = useState([]);
  const [threadId, setThreadId] = useState(() => chatAPI.getThreadId());
  const listRef = useRef(null);
  const abortRef = useRef(null);

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, loading, streaming]);
  useEffect(() => () => abortRef.current?.(), []);

  const finish = (message) => {
    if (message) setMessages((m) => [...m, message]);
    setStreaming('');
    setAgents([]);
    setLoading(false);
    abortRef.current = null;
  };

  const send = (text) => {
    const q = (text ?? input).trim();
    if (!q || loading) return;
    setInput('');
    setMessages((m) => [...m, { role: 'user', content: q }]);
    setLoading(true);
    let failed = false;
    abortRef.current = chatAPI.sendMessageStream(q, threadId, {
      onToken: (token) => setStreaming((prev) => prev + token),
      onProgress: setAgents,
      onDone: (full) => {
        if (failed) return; // the server also sends "done" after an error
        finish(full ? { role: 'assistant', content: full } : { role: 'error', content: 'No answer came back. Ask again.' });
      },
      onError: (err) => {
        failed = true;
        const busy = /429|quota|503|high demand|overloaded/i.test(err);
        finish({
          role: 'error',
          content: busy
            ? 'Gemini’s free limit is reached or it is busy. Wait a minute, then ask again.'
            : `That didn’t work: ${String(err).slice(0, 220)}`,
        });
      },
    });
  };

  const stop = () => {
    abortRef.current?.();
    finish(streaming ? { role: 'assistant', content: streaming } : null);
  };

  const reset = () => {
    abortRef.current?.();
    finish();
    setMessages([]);
    setThreadId(chatAPI.resetThread());
  };

  const prompts = [
    `Should I worry about ${symbol} right now?`,
    `Give me the full team’s view on ${symbol}`,
    `How has ${symbol} traded this month?`,
    'Explain RSI in plain words',
  ];

  return (
    <section aria-label="Ask the analysts" className="flex flex-col h-full min-h-0 bg-bg-subtle rounded-lg overflow-hidden">
      <div className="flex items-center justify-between px-5 pt-4 pb-1">
        <h2 className="text-lg font-bold">Ask the analysts</h2>
        {messages.length > 0 && <Button variant="ghost" size="sm" onClick={reset}>New chat</Button>}
      </div>

      <div ref={listRef} aria-live="polite" className="flex-1 min-h-0 overflow-y-auto px-5 py-3 space-y-5">
        {messages.length === 0 && !loading && (
          <div>
            <p className="text-text-secondary leading-relaxed max-w-sm">
              Four analysts read the chart, the accounts, the news and the mood. Ask one question or ask for the full team.
            </p>
            <ul className="mt-4 border-t border-border-strong/50">
              {prompts.map((p) => (
                <li key={p} className="border-b border-border-strong/50">
                  <button onClick={() => send(p)} className="w-full py-3 text-left text-[15px] font-medium text-accent hover:underline underline-offset-4 focus-ring rounded">
                    {p}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}

        {messages.map((m, i) => <Message key={i} {...m} />)}

        {loading && (
          <div>
            {streaming && <Message role="assistant" content={streaming} />}
            <p className="mt-2 text-sm text-text-muted animate-pulse">
              {agents.length > 0 ? `Working: ${agents.map(agentName).join(', ')}` : streaming ? 'Writing' : 'Reading the data. A full team view takes a few minutes.'}
            </p>
          </div>
        )}
      </div>

      <form onSubmit={(e) => { e.preventDefault(); send(); }} className="p-3 flex gap-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          aria-label="Your question"
          placeholder={`Ask about ${symbol} or any stock`}
          className="flex-1 min-w-0 h-11 rounded border border-border-strong bg-white px-3.5 text-[15px] placeholder:text-text-muted focus-ring"
        />
        {loading ? (
          <Button type="button" variant="secondary" onClick={stop} className="h-11 w-11 px-0" aria-label="Stop"><Square className="w-4 h-4" /></Button>
        ) : (
          <Button type="submit" disabled={!input.trim()} className="h-11 w-11 px-0" aria-label="Send question"><ArrowUp className="w-5 h-5" /></Button>
        )}
      </form>
    </section>
  );
}

function Message({ role, content }) {
  if (role === 'user') {
    return <p className="ml-8 w-fit max-w-[85%] ml-auto rounded-lg rounded-br-none bg-accent text-white px-3.5 py-2 text-[15px] whitespace-pre-wrap">{content}</p>;
  }
  if (role === 'error') {
    return <p role="alert" className="border-l-4 border-accent-gold pl-3 text-[15px] break-words">{content}</p>;
  }
  return <Markdown text={content} className="text-[15px] leading-relaxed text-text-secondary" />;
}
