-- Tabelas que o enem.Service usa. No app, elas vêm da migração
-- migrations/sqlite/007_enem_questions.sql do Logbook; os testes daqui criam
-- as mesmas a partir deste arquivo. Mudou uma, mude a outra.
CREATE TABLE IF NOT EXISTS enem_questions (
  id TEXT PRIMARY KEY,
  year INTEGER NOT NULL,
  number INTEGER NOT NULL,
  area TEXT NOT NULL,
  stem TEXT NOT NULL,
  alternatives_json TEXT NOT NULL,
  answer_key TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_enem_questions_year_area ON enem_questions(year, area);

CREATE TABLE IF NOT EXISTS enem_embeddings (
  question_id TEXT PRIMARY KEY REFERENCES enem_questions(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL,
  vector BLOB NOT NULL,
  dims INTEGER NOT NULL,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
