# Workspace

## Overview

pnpm workspace monorepo using TypeScript, plus a standalone Python Streamlit app for emotion sentiment analysis.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## Python Streamlit App (sentiment-app/)

A text emotion sentiment analysis web app that detects 7 emotions from any input text.

- **Location**: `sentiment-app/app.py`
- **README**: `sentiment-app/README.md`
- **Framework**: Streamlit 1.56
- **Emotions Detected**: Happy, Sad, Angry, Fear, Disgust, Surprise, Neutral
- **Technique**: Keyword lexicon matching with negative-tone modifier
- **Lexicons**: Curated word lists (~80-110 keywords per emotion class)
- **Negative Tone**: Separate modifier lexicon (~80 words) that penalises Happy and boosts Sad/Angry
- **Visuals**: Matplotlib bar chart + Streamlit progress bars
- **Run**: `cd sentiment-app && streamlit run app.py --server.port 5000`
- **Average accuracy**: 77% across all 7 emotion classes

## Key Commands

- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/api-server run dev` — run API server locally

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.
