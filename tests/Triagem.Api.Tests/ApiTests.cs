using System.Net;
using System.Net.Http.Json;
using Microsoft.AspNetCore.Mvc.Testing;

namespace Triagem.Api.Tests;

/// <summary>Sobe a API com o modelo ONNX real. Precisa de `python train/train.py` antes.</summary>
public class ApiTests(WebApplicationFactory<Program> factory) : IClassFixture<WebApplicationFactory<Program>>
{
    private static readonly string ModelDir = Path.GetFullPath(
        Path.Combine(AppContext.BaseDirectory, "../../../../../models"));

    private HttpClient Client() => factory.WithWebHostBuilder(b =>
    {
        b.UseSetting("Model:Directory", ModelDir);
        b.UseSetting("Llm:Provider", "None");
    }).CreateClient();

    private sealed record Result(string Category, float? Confidence, string Source);

    [Fact]
    public async Task Ml_mode_classifies_with_real_model()
    {
        Assert.True(File.Exists(Path.Combine(ModelDir, "classifier.onnx")), "rode python train/train.py antes");

        var response = await Client().PostAsJsonAsync("/triage", new { text = "I want my money back for this order", mode = "ml" });
        response.EnsureSuccessStatusCode();
        var result = await response.Content.ReadFromJsonAsync<Result>();

        Assert.Equal("REFUND", result!.Category);
        Assert.Equal("ml", result.Source);
    }

    [Fact]
    public async Task Llm_mode_without_provider_returns_503()
    {
        Assert.True(File.Exists(Path.Combine(ModelDir, "classifier.onnx")), "rode python train/train.py antes");

        var response = await Client().PostAsJsonAsync("/triage", new { text = "hello", mode = "llm" });
        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
    }
}
