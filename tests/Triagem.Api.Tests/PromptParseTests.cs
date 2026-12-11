using Triagem.Api.Llm;

namespace Triagem.Api.Tests;

public class PromptParseTests
{
    private static readonly string[] Labels = ["ORDER", "REFUND"];

    [Fact]
    public void Reads_json_wrapped_in_text()
    {
        var (category, reply) = Prompt.Parse("Sure:\n```json\n{\"category\": \"refund\", \"reply\": \"Hi\"}\n```", Labels);
        Assert.Equal("REFUND", category);
        Assert.Equal("Hi", reply);
    }

    [Fact]
    public void Unknown_category_becomes_UNKNOWN()
    {
        var (category, _) = Prompt.Parse("{\"category\": \"BILLING\", \"reply\": \"\"}", Labels);
        Assert.Equal("UNKNOWN", category);
    }

    [Fact]
    public void No_json_becomes_UNKNOWN()
    {
        var (category, _) = Prompt.Parse("I cannot help with that.", Labels);
        Assert.Equal("UNKNOWN", category);
    }
}
