using Anthropic;
using Anthropic.Models.Beta.Messages;

namespace Triagem.Api.Llm;

/// <summary>Claude pelo SDK oficial da Anthropic (lê ANTHROPIC_API_KEY ou o login do `ant auth login`).</summary>
public sealed class AnthropicLlmClassifier(AnthropicClient client, string model) : ILlmClassifier
{
    public string Name => $"anthropic:{model}";

    public async Task<LlmAnswer> ClassifyAsync(string text, IReadOnlyList<string> labels, CancellationToken ct)
    {
        var response = await client.Beta.Messages.Create(new MessageCreateParams
        {
            Model = model,
            MaxTokens = 1024,
            System = Prompt.System,
            // Classificação é tarefa simples: esforço baixo gasta menos tokens.
            OutputConfig = new BetaOutputConfig { Effort = Effort.Low },
            // Se o modelo recusar, a API tenta de novo num modelo de reserva na mesma chamada.
            Betas = ["server-side-fallback-2026-07-01"],
            Fallbacks = new Default(),
            Messages = [new BetaUserMessageParam { Content = Prompt.User(text, labels) }],
        }, ct);

        if (response.StopReason == "refusal")
            return new LlmAnswer("UNKNOWN", "", response.Usage.InputTokens, response.Usage.OutputTokens);

        var raw = string.Concat(response.Content
            .Select(b => b.TryPickText(out BetaTextBlock? t) ? t.Text : ""));
        var (category, reply) = Prompt.Parse(raw, labels);
        return new LlmAnswer(category, reply, response.Usage.InputTokens, response.Usage.OutputTokens);
    }
}
