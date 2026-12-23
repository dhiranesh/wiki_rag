import React from 'react';
import { SparkleIcon } from './Icons.jsx';

const STARTER_PROMPTS = [
  {
    tag: 'Economic Survey 2023-24',
    text: 'What was the total value of trade between India and Mauritius in FY23?',
  },
  {
    tag: 'Chart Lookup',
    text: 'According to Chart IV.13 of the Economic Survey 2024-25, what was the all-India tomato production in 2023-24?',
  },
  {
    tag: 'CAG Audit Report',
    text: 'What was the total amount locked in income tax cases pending under appeal as of 31 January 2020?',
  },
  {
    tag: 'Multi-document',
    text: 'What is the combined amount set apart for the Kerala Registration and Revenue Departments in the 2026-27 Budget?',
  },
];

export default function WelcomeState({ mode, onPickPrompt }) {
  return (
    <div className="welcome">
      <div className="welcome-badge">
        <SparkleIcon size={14} />
        <span>
          {mode === 'rag' ? 'Multimodal RAG Pipeline' : 'Local Gemma 128K Direct'}
        </span>
      </div>

      <h2>Ask your documents anything</h2>
      <p>
        Query Economic Surveys, CAG audit reports, budgets, and scanned annexures
        with citations and figure crops. You can also attach a{' '}
        <strong>JPEG</strong> or <strong>PNG</strong> image below for multimodal
        questions.
      </p>

      <div className="starter-grid">
        {STARTER_PROMPTS.map((item) => (
          <button
            key={item.text}
            type="button"
            className="starter-card"
            onClick={() => onPickPrompt(item.text)}
          >
            <span className="starter-tag">{item.tag}</span>
            <span className="starter-text">{item.text}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
