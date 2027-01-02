import { useMemo } from 'react';
import { marked } from 'marked';
import Markdown from './Markdown';
import { keyPoints } from '../utils/report';
import { cn } from '../utils/cn';

const TONE = { bullish: 'text-accent-green', bearish: 'text-accent-red', unavailable: 'text-text-muted' };

/** A report's summary table, laid out by what it holds: figures over several
 *  years stay a table, anything else becomes one row per point. */
export default function KeyPoints({ text }) {
  const points = useMemo(() => {
    const table = marked.lexer(text).find((t) => t.type === 'table');
    return table && keyPoints(table.header.map((c) => c.text), table.rows.map((row) => row.map((c) => c.text)));
  }, [text]);
  if (!points) return <Markdown text={text} className="report-key text-text-secondary" />;
  return points.years ? <Years {...points.years} /> : <Points rows={points.rows} />;
}

function Points({ rows }) {
  return (
    <ul className="border bg-bg-subtle divide-y">
      {rows.map((row, i) => {
        const figure = row.value || row.mood;
        return (
          <li key={i} className={cn('px-4 sm:px-5 py-4 grid gap-x-6 gap-y-2 items-baseline grid-cols-[minmax(0,1fr)_auto]', figure ? 'sm:grid-cols-[11rem_8.5rem_minmax(0,1fr)]' : 'sm:grid-cols-[11rem_minmax(0,1fr)]')}>
            <div className={figure ? undefined : 'max-sm:col-span-2'}>
              <p className="font-semibold leading-snug">{row.name}</p>
              {row.about && <p className="mt-0.5 text-sm text-text-muted break-words">{row.about}</p>}
            </div>
            {row.value && <p className="text-xl font-bold leading-snug max-sm:text-right">{row.value}</p>}
            {row.mood && (
              <div className="max-sm:text-right">
                <p className={cn('text-lg font-bold leading-snug', TONE[row.mood.word.toLowerCase()])}>{row.mood.word}</p>
                {row.mood.rest && <p className="mt-0.5 text-sm text-text-muted">{row.mood.rest}</p>}
              </div>
            )}
            <div className="max-sm:col-span-2 text-[15px] leading-relaxed break-words">
              {row.says.map((line, j) => <p key={j} className={j < row.says.length - 1 ? 'mb-1 text-text-primary' : 'text-text-secondary'}>{line}</p>)}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function Years({ head, rows }) {
  const last = head.length - 1;
  return (
    <div className="border bg-bg-subtle">
      <table className="max-sm:hidden w-full">
        <thead>
          <tr className="border-b text-sm text-text-muted">
            {head.map((h, i) => <th key={i} scope="col" className={cn('px-5 py-3 font-normal align-bottom', i ? 'text-right' : 'text-left')}>{h}</th>)}
          </tr>
        </thead>
        <tbody className="divide-y">
          {rows.map((row, i) => (
            <tr key={i}>
              <th scope="row" className="px-5 py-3.5 text-left font-semibold">{row[0]}</th>
              {row.slice(1).map((cell, j) => <td key={j} className={cn('px-5 py-3.5 text-right whitespace-nowrap', j + 1 === last ? 'text-lg font-bold' : 'text-text-secondary')}>{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <ul className="sm:hidden divide-y">
        {rows.map((row, i) => (
          <li key={i} className="px-4 py-4">
            <p className="font-semibold">{row[0]}</p>
            <dl className="mt-2 grid grid-cols-[repeat(auto-fit,minmax(5rem,1fr))] gap-3">
              {row.slice(1).map((cell, j) => <div key={j} className="flex flex-col-reverse justify-end"><dd className={j + 1 === last ? 'font-bold' : 'text-text-secondary'}>{cell}</dd><dt className="text-sm text-text-muted">{head[j + 1].replace(/\s*\(.*\)$/, '')}</dt></div>)}
            </dl>
          </li>
        ))}
      </ul>
    </div>
  );
}
