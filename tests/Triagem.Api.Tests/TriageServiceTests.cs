using Triagem.Api.Classification;
using Triagem.Api.Llm;
using Triagem.Api.Triage;

namespace Triagem.Api.Tests;

public class TriageServiceTests
{
    private static readonly string[] Labels = ["ORDER", "REFUND"];

    private sealed class FakeClassifier(float confidence) : IClassifier
    {
        public IReadOnlyList<string> Labels => TriageServiceTests.Labels;
        public Prediction Predict(string text) => new("ORDER", confidence);
    }

    private sealed class FakeLlm : ILlmClassifier
    {
        public int Calls { get; private set; }
        public string Name => "fake";
        public Task<LlmAnswer> ClassifyAsync(string text, IReadOnlyList<string> labels, CancellationToken ct)
        {
            Calls++;
            return Task.FromResult(new LlmAnswer("REFUND", "We are on it.", 100, 20));
        }
    }

    private static TriageService Service(float confidence, ILlmClassifier llm) =>
        new(new FakeClassifier(confidence), llm, new TriageOptions { Threshold = 0.7f });

    [Fact]
    public async Task Hybrid_with_high_confidence_does_not_call_llm()
    {
        var llm = new FakeLlm();
        var result = await Service(0.95f, llm).TriageAsync(new("where is my order"), default);

        Assert.Equal("ml", result.Source);
        Assert.Equal("ORDER", result.Category);
        Assert.Equal(0, llm.Calls);
    }

    [Fact]
    public async Task Hybrid_with_low_confidence_calls_llm()
    {
        var llm = new FakeLlm();
        var result = await Service(0.4f, llm).TriageAsync(new("money back??"), default);

        Assert.Equal("llm", result.Source);
        Assert.Equal("REFUND", result.Category);
        Assert.Equal(0.4f, result.Confidence);
        Assert.Equal(1, llm.Calls);
    }

    [Fact]
    public async Task Hybrid_without_llm_returns_ml_guess_flagged()
    {
        var result = await Service(0.4f, new NoLlmClassifier()).TriageAsync(new("money back??"), default);

        Assert.Equal("ml-low-confidence", result.Source);
        Assert.Equal("ORDER", result.Category);
    }

    [Fact]
    public async Task Ml_mode_never_calls_llm()
    {
        var llm = new FakeLlm();
        await Service(0.1f, llm).TriageAsync(new("x", TriageMode.Ml), default);
        Assert.Equal(0, llm.Calls);
    }

    [Fact]
    public async Task Llm_mode_always_calls_llm()
    {
        var llm = new FakeLlm();
        await Service(0.99f, llm).TriageAsync(new("x", TriageMode.Llm), default);
        Assert.Equal(1, llm.Calls);
    }
}
