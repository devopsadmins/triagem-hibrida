using Microsoft.Extensions.AI;

namespace Triagem.Api.Llm;

/// <summary>Qualquer provedor com IChatClient (Microsoft.Extensions.AI). Aqui: Ollama local, sem custo.</summary>
public sealed class ChatClientLlmClassifier(IChatClient chat, string name) : ILlmClassifier
{
    public string Name => name;

    public async Task<LlmAnswer> ClassifyAsync(string text, IReadOnlyList<string> labels, CancellationToken ct)
    {
        var response = await chat.GetResponseAsync(
            [new ChatMessage(ChatRole.System, Prompt.System), new ChatMessage(ChatRole.User, Prompt.User(text, labels))],
            new ChatOptions { ResponseFormat = ChatResponseFormat.Json, Temperature = 0 },
            ct);

        var (category, reply) = Prompt.Parse(response.Text, labels);
        return new LlmAnswer(category, reply,
            response.Usage?.InputTokenCount ?? 0, response.Usage?.OutputTokenCount ?? 0);
    }
}

/// <summary>Usado quando nenhum LLM está configurado.</summary>
public sealed class NoLlmClassifier : ILlmClassifier
{
    public string Name => "none";

    public Task<LlmAnswer> ClassifyAsync(string text, IReadOnlyList<string> labels, CancellationToken ct) =>
        throw new LlmUnavailableException("Nenhum LLM configurado (Llm:Provider = None).");
}
