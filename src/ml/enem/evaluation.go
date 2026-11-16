package enem

import "github.com/Logbook-Team/Logbook-ML/src/ml/vec"

func (s *Service) EvaluationCorpus() ([]Question, error) {
	repo, err := s.repository()
	if err != nil {
		return nil, err
	}
	candidates, err := repo.embeddedQuestions(vec.EmbedModel, Filter{})
	if err != nil {
		return nil, err
	}
	questions := make([]Question, 0, len(candidates))
	for _, c := range candidates {
		questions = append(questions, c.Question)
	}
	return questions, nil
}
