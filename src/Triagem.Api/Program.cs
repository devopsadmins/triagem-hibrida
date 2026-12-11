using System.Text.Json;
using System.Text.Json.Serialization;
using Anthropic;
using OllamaSharp;
using Triagem.Api.Classification;
using Triagem.Api.Llm;
using Triagem.Api.Triage;

var builder = WebApplication.CreateBuilder(args);
var config = builder.Configuration;

builder.Services.ConfigureHttpJsonOptions(o =>
    o.SerializerOptions.Converters.Add(new JsonStringEnumConverter(JsonNamingPolicy.CamelCase)));

builder.Services.AddSingleton<IClassifier>(_ =>
{
    var dir = config["Model:Directory"] ?? "models";
    return new OnnxClassifier(Path.Combine(dir, "classifier.onnx"), Path.Combine(dir, "labels.json"));
});

builder.Services.AddSingleton<ILlmClassifier>(_ =>
{
    var model = config["Llm:Model"];
    return (config["Llm:Provider"] ?? "None").ToLowerInvariant() switch
    {
        "anthropic" => new AnthropicLlmClassifier(new AnthropicClient(), model ?? "claude-opus-5-5"),
        "ollama" => new ChatClientLlmClassifier(
            new OllamaApiClient(new Uri(config["Llm:Endpoint"] ?? "http://localhost:11434"), model ?? "llama3.2"),
            $"ollama:{model ?? "llama3.2"}"),
        _ => new NoLlmClassifier(),
    };
});

builder.Services.AddSingleton(config.GetSection("Triage").Get<TriageOptions>() ?? new TriageOptions());
builder.Services.AddSingleton<TriageService>();

var app = builder.Build();

app.MapGet("/health", (ILlmClassifier llm) => Results.Ok(new { status = "ok", llm = llm.Name }));

app.MapGet("/labels", (IClassifier classifier) => classifier.Labels);

app.MapPost("/triage", async (TriageRequest request, TriageService service, CancellationToken ct) =>
{
    if (string.IsNullOrWhiteSpace(request.Text))
        return Results.BadRequest(new { error = "text vazio" });
    try
    {
        return Results.Ok(await service.TriageAsync(request, ct));
    }
    catch (LlmUnavailableException e)
    {
        return Results.Problem(e.Message, statusCode: StatusCodes.Status503ServiceUnavailable);
    }
});

app.Run();

public partial class Program;
