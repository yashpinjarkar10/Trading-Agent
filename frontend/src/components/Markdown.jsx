import { useMemo } from 'react';
import { marked } from 'marked';
import SafeHTML from './SafeHTML';

/** Renders analyst and chat text (Markdown), sanitised before it reaches the page. */
export default function Markdown({ text, className = '' }) {
  const html = useMemo(() => marked.parse(text || '', { gfm: true, breaks: true }), [text]);
  return <SafeHTML className={`prose-report ${className}`} html={html} />;
}
