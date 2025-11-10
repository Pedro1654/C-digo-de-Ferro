# 🚀 Git Commands Cheat Sheet - PHP Vulnerability Scanner

## 📋 Comandos Diários

### Começar o Dia
```bash
# Atualizar seu repositório local
git checkout develop
git pull origin develop
git fetch --all --prune
```

### Criar Nova Feature
```bash
# Sempre partir de develop atualizada
git checkout develop
git pull origin develop
git checkout -b feature/23-implementar-ast-parser

# Formato: feature/ISSUE_ID-descricao-curta
```

### Commits com Conventional Commits
```bash
# Feature nova
git commit -m "feat(ml): add AST parser for PHP code analysis"

# Bug fix
git commit -m "fix(backend): correct JWT token expiration"

# Documentação
git commit -m "docs: update API endpoints documentation"

# Refatoração
git commit -m "refactor(frontend): simplify vulnerability viewer component"

# Testes
git commit -m "test(ml): add unit tests for SQL injection detector"

# Performance
git commit -m "perf(backend): optimize database queries for scan history"

# Build/CI
git commit -m "ci: add integration tests to pipeline"

# Chore (manutenção)
git commit -m "chore: update dependencies"
```

### Push e Criar PR
```bash
# Primeiro push da branch
git push -u origin feature/23-implementar-ast-parser

# Pushes subsequentes
git push

# Criar PR via CLI
gh pr create --title "feat(ml): Add AST parser for PHP code analysis" \
             --body "Closes #23" \
             --base develop \
             --label "area:ml,type:feature"
```

## 🔄 Sincronização e Merges

### Atualizar Feature Branch com Develop
```bash
# Método 1: Merge (recomendado para features longas)
git checkout feature/sua-feature
git merge develop

# Método 2: Rebase (para histórico linear)
git checkout feature/sua-feature
git rebase develop

# Se houver conflitos durante rebase
git rebase --continue  # após resolver
git rebase --abort     # cancelar
```

### Squash Commits Antes do PR
```bash
# Combinar últimos 3 commits
git rebase -i HEAD~3

# No editor, mudar 'pick' para 'squash' nos commits que quer combinar
# Salvar e escrever mensagem final do commit
```

## 🚨 Hotfix em Produção

```bash
# Criar hotfix a partir de main
git checkout main
git pull origin main
git checkout -b hotfix/67-corrigir-bypass-autenticacao

# Fazer correção
git add .
git commit -m "fix(security): patch authentication bypass vulnerability"

# Push e criar PR para main
git push -u origin hotfix/67-corrigir-bypass-autenticacao
gh pr create --base main --label "type:hotfix,P0-critical"

# Após merge em main, fazer merge em develop também
git checkout develop
git pull origin develop
git merge main
git push origin develop
```

## 🏷️ Release Process

```bash
# Criar release branch
git checkout develop
git pull origin develop
git checkout -b release/v1.0.0

# Atualizar versões nos arquivos
# - package.json (frontend)
# - pom.xml (backend)
# - setup.py (ml-engine)
# - CHANGELOG.md

git add .
git commit -m "chore: bump version to 1.0.0"

# Criar PR para main
gh pr create --base main --title "Release v1.0.0"

# Após aprovação e merge, criar tag
git checkout main
git pull origin main
git tag -a v1.0.0 -m "Release version 1.0.0 - Production ready"
git push origin v1.0.0

# Merge de volta em develop
git checkout develop
git merge main
git push origin develop
```

## 🧪 Experimentos ML

```bash
# Branch de experimento
git checkout develop
git checkout -b experiment/ml-bert-fine-tuning

# Após experimento
# Se bem-sucedido -> PR para develop
# Se falhou -> apenas deletar branch

# Deletar branch local e remota
git checkout develop
git branch -D experiment/ml-bert-fine-tuning
git push origin --delete experiment/ml-bert-fine-tuning
```

## 🔍 Comandos Úteis

### Visualização
```bash
# Ver branches locais e remotas
git branch -a

# Ver log bonito
git log --oneline --graph --all --decorate

# Ver mudanças não commitadas
git status -s

# Ver diferenças
git diff                    # unstaged
git diff --staged          # staged
git diff develop...HEAD    # entre branches
```

### Limpeza
```bash
# Remover branches locais já mergeadas
git branch --merged | grep -v "\*\|main\|develop" | xargs -n 1 git branch -d

# Limpar branches remotas deletadas
git fetch --prune

# Limpar arquivos não tracked
git clean -fd

# Reset para último commit (CUIDADO!)
git reset --hard HEAD
```

### Stash (Guardar trabalho temporariamente)
```bash
# Guardar mudanças
git stash save "WIP: implementando parser"

# Listar stashes
git stash list

# Aplicar stash
git stash pop              # aplica e remove
git stash apply stash@{0}  # aplica sem remover

# Deletar stash
git stash drop stash@{0}
```

### Busca e Histórico
```bash
# Buscar em todos os arquivos
git grep "SQL_INJECTION"

# Ver quem mudou cada linha
git blame src/detector.py

# Buscar commit por mensagem
git log --grep="sql injection"

# Ver commits de um autor
git log --author="João"

# Ver mudanças em arquivo específico
git log -p ml-engine/src/detector.py
```

## 🆘 Resolução de Problemas

### Desfazer Último Commit (não pushed)
```bash
# Manter mudanças
git reset --soft HEAD~1

# Descartar mudanças
git reset --hard HEAD~1
```

### Desfazer Commit Já Pushed
```bash
# Criar novo commit que desfaz o anterior
git revert HEAD
git push
```

### Resolver Conflitos
```bash
# Durante merge/rebase
git status                 # ver arquivos em conflito
# Editar arquivos manualmente
git add arquivo-resolvido.py
git merge --continue       # ou git rebase --continue
```

### Recuperar Branch Deletada
```bash
# Encontrar o commit
git reflog

# Recriar branch
git checkout -b recovery-branch abc1234
```

## 📝 Aliases Úteis

Adicione ao seu `~/.gitconfig`:

```ini
[alias]
    # Atalhos básicos
    st = status -s
    co = checkout
    br = branch
    ci = commit
    
    # Log bonito
    lg = log --graph --pretty=format:'%Cred%h%Creset -%C(yellow)%d%Creset %s %Cgreen(%cr) %C(bold blue)<%an>%Creset' --abbrev-commit
    
    # Ver último commit
    last = log -1 HEAD
    
    # Branches não mergeadas
    unmerged = branch --no-merged
    
    # Criar feature branch
    feature = "!f() { git checkout develop && git pull && git checkout -b feature/$1; }; f"
    
    # Criar bugfix branch  
    bugfix = "!f() { git checkout develop && git pull && git checkout -b bugfix/$1; }; f"
    
    # Limpar branches mergeadas
    cleanup = "!git branch --merged | grep -v '\\*\\|main\\|develop' | xargs -n 1 git branch -d"
```

## 🎯 Regras de Ouro

1. **NUNCA** fazer push direto em `main` ou `develop`
2. **SEMPRE** criar PR para code review
3. **SEMPRE** atualizar sua branch antes de criar PR
4. **NUNCA** commitar secrets ou credenciais
5. **SEMPRE** escrever mensagens de commit descritivas
6. **TESTAR** localmente antes do push
7. **RESOLVER** conflitos localmente antes do PR
8. **USAR** labels apropriadas nas PRs
9. **LINKAR** PR com issue correspondente
10. **REVISAR** seu próprio código antes de pedir review

## 🔗 Links Rápidos

- [Criar Issue](https://github.com/seu-usuario/php-vulnerability-scanner/issues/new/choose)
- [Ver PRs](https://github.com/seu-usuario/php-vulnerability-scanner/pulls)
- [Board Kanban](https://github.com/seu-usuario/php-vulnerability-scanner/projects/1)
- [Actions/CI](https://github.com/seu-usuario/php-vulnerability-scanner/actions)
- [Wiki](https://github.com/seu-usuario/php-vulnerability-scanner/wiki)