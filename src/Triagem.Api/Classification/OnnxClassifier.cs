using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Triagem.Api.Classification;

public sealed record Prediction(string Label, float Confidence);

public interface IClassifier
{
    IReadOnlyList<string> Labels { get; }
    Prediction Predict(string text);
}

/// <summary>
/// Roda o modelo treinado em Python (scikit-learn exportado para ONNX) dentro do processo .NET.
/// </summary>
public sealed class OnnxClassifier : IClassifier, IDisposable
{
    private readonly InferenceSession _session;

    public OnnxClassifier(string modelPath, string labelsPath)
    {
        _session = new InferenceSession(modelPath);
        Labels = JsonSerializer.Deserialize<string[]>(File.ReadAllText(labelsPath))
                 ?? throw new InvalidOperationException($"labels vazios em {labelsPath}");
    }

    public IReadOnlyList<string> Labels { get; }

    public Prediction Predict(string text)
    {
        // O treino usa texto em minúsculas; a inferência precisa fazer o mesmo.
        var input = new DenseTensor<string>(new[] { text.ToLowerInvariant() }, new[] { 1, 1 });
        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor("text", input) });

        var probabilities = results.First(r => r.Name == "probabilities").AsTensor<float>();
        var best = 0;
        for (var i = 1; i < Labels.Count; i++)
            if (probabilities[0, i] > probabilities[0, best]) best = i;

        return new Prediction(Labels[best], probabilities[0, best]);
    }

    public void Dispose() => _session.Dispose();
}
