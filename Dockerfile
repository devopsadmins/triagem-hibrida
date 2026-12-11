# 1) Treina o modelo em Python e exporta para ONNX
FROM python:3.13-slim AS train
WORKDIR /app
COPY train/requirements.txt train/
RUN pip install --no-cache-dir -r train/requirements.txt
COPY train/ train/
RUN python train/download_data.py && python train/train.py

# 2) Compila a API .NET
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src
COPY src/Triagem.Api/Triagem.Api.csproj src/Triagem.Api/
RUN dotnet restore src/Triagem.Api/Triagem.Api.csproj
COPY src/ src/
RUN dotnet publish src/Triagem.Api -c Release -o /out --no-restore

# 3) Imagem final: só o runtime, a API e o modelo
FROM mcr.microsoft.com/dotnet/aspnet:10.0
# O StringNormalizer do ONNX Runtime (usado pelo TF-IDF) exige o locale en_US.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends locales \
    && sed -i 's/^# *en_US.UTF-8/en_US.UTF-8/' /etc/locale.gen 2>/dev/null; locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*
ENV LANG=en_US.UTF-8
WORKDIR /app
COPY --from=build /out .
COPY --from=train /app/models ./models
ENV Model__Directory=/app/models ASPNETCORE_URLS=http://+:8080
EXPOSE 8080
ENTRYPOINT ["dotnet", "Triagem.Api.dll"]
