// Package vec holds the vector encoding and similarity helpers of the ML
// features (same encoding as the Logbook internal/embedding package, so the
// vectors stored in the workspace stay readable by both).
package vec

import (
	"encoding/binary"
	"math"
)

// Encode packs a vector as little-endian float32 bytes for SQLite BLOB storage.
func Encode(values []float32) []byte {
	buf := make([]byte, 4*len(values))
	for i, value := range values {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(value))
	}
	return buf
}

// Decode reverses Encode; a malformed blob decodes to nil.
func Decode(blob []byte) []float32 {
	if len(blob)%4 != 0 {
		return nil
	}
	out := make([]float32, len(blob)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(blob[i*4:]))
	}
	return out
}

// Cosine returns the cosine similarity of two equal-length vectors, or 0.
func Cosine(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		av := float64(a[i])
		bv := float64(b[i])
		dot += av * bv
		normA += av * av
		normB += bv * bv
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

// EmbedModel is the Ollama embedding model every ML feature uses. It must be
// the same model the app embeds with (ai.EmbedModel in the Logbook), because
// the classifier was trained on these vectors; the Logbook has a test that
// checks the two constants match.
const EmbedModel = "nomic-embed-text"
