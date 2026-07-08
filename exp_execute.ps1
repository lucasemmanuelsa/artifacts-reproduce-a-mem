$nomes = @(30, 40, 50)

foreach ($nome in $nomes) {
    python test_advanced_robust.py `
        --backend ollama `
        --model qwen2.5:1.5b `
        --dataset data/locomo10.json `
        --retrieve_k $nome `
        --output "qwen2.5_1.5b$nome.json"
}