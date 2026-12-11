using System.Diagnostics;
using Triagem.Api.Classification;
using Triagem.Api.Llm;

namespace Triagem.Api.Triage;

public enum TriageMode { Ml, Llm, Hybrid }

public sealed record TriageRequest(string Text, TriageMode Mode = TriageMode.Hybrid);

public sealed record TriageResult(
    string Category,
    float? Confidence,
    string Source,
    string? SuggestedReply,
    double LatencyMs,
    long LlmInputTokens,
    long LlmOutputTokens);

public sealed class TriageOptions
{
    /// <summary>Abaixo desta confiança, o modo híbrido chama o LLM.</summary>
    public float Threshold { get; set; } = 0.7f;
}

public sealed class TriageService(IClassifier classifier, ILlmClassifier llm, TriageOptions options)
{
    public async Task<TriageResult> TriageAsync(TriageRequest request, CancellationToken ct)
    {
        var sw = Stopwatch.StartNew();

        if (request.Mode == TriageMode.Llm)
            return await AskLlm(request.Text, null, sw, ct);

        var prediction = classifier.Predict(request.Text);
        var confident = prediction.Confidence >= options.Threshold;

        if (request.Mode == TriageMode.Ml || confident)
            return new TriageResult(prediction.Label, prediction.Confidence, "ml", null, sw.Elapsed.TotalMilliseconds, 0, 0);

        try
        {
            return await AskLlm(request.Text, prediction.Confidence, sw, ct);
        }
        catch (LlmUnavailableException)
        {
            // Sem LLM, o híbrido devolve o palpite do modelo e avisa que a confiança é baixa.
            return new TriageResult(prediction.Label, prediction.Confidence, "ml-low-confidence", null,
                sw.Elapsed.TotalMilliseconds, 0, 0);
        }
    }

    private async Task<TriageResult> AskLlm(string text, float? mlConfidence, Stopwatch sw, CancellationToken ct)
    {
        var answer = await llm.ClassifyAsync(text, classifier.Labels, ct);
        return new TriageResult(answer.Category, mlConfidence, "llm", answer.SuggestedReply,
            sw.Elapsed.TotalMilliseconds, answer.InputTokens, answer.OutputTokens);
    }
}
