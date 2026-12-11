namespace Triagem.Api.Llm;

public sealed record LlmAnswer(string Category, string SuggestedReply, long InputTokens, long OutputTokens);

public interface ILlmClassifier
{
    string Name { get; }
    Task<LlmAnswer> ClassifyAsync(string text, IReadOnlyList<string> labels, CancellationToken ct);
}

public sealed class LlmUnavailableException(string message) : Exception(message);

internal static class Prompt
{
    public const string System =
        "You triage customer support tickets. Pick exactly one category from the list given. " +
        "Then write a short, polite first reply to the customer (2 or 3 sentences) in the same language as the ticket. " +
        "Answer only with JSON: {\"category\": \"<one of the categories>\", \"reply\": \"<reply>\"}.";

    public static string User(string text, IReadOnlyList<string> labels) =>
        $"Categories: {string.Join(", ", labels)}\n\nTicket:\n{text}";

    /// <summary>Lê o JSON da resposta e garante que a categoria existe na lista.</summary>
    public static (string Category, string Reply) Parse(string raw, IReadOnlyList<string> labels)
    {
        var start = raw.IndexOf('{');
        var end = raw.LastIndexOf('}');
        if (start < 0 || end <= start) return ("UNKNOWN", raw.Trim());

        using var doc = global::System.Text.Json.JsonDocument.Parse(raw[start..(end + 1)]);
        var category = doc.RootElement.TryGetProperty("category", out var c) ? c.GetString() ?? "" : "";
        var reply = doc.RootElement.TryGetProperty("reply", out var r) ? r.GetString() ?? "" : "";
        var match = labels.FirstOrDefault(l => string.Equals(l, category.Trim(), StringComparison.OrdinalIgnoreCase));
        return (match ?? "UNKNOWN", reply);
    }
}
