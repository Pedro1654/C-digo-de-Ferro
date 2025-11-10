# 🚀 Configuração GitHub e Estratégia de Branches

## 📊 Estrutura de Branches

### Branch Principal
```
main (production)
├── develop (staging)
│   ├── feature/*
│   ├── bugfix/*
│   ├── hotfix/*
│   ├── release/*
│   └── experiment/*
```

### 1. **Branches Permanentes**

#### `main`
- **Propósito**: Código em produção
- **Proteções**: 
  - Require PR reviews (mínimo 2 aprovações)
  - Require status checks (todos os testes passando)
  - Require branches to be up to date
  - Include administrators
  - Restrict who can push (apenas via PR)
- **Deploy**: Automático para produção

#### `develop`
- **Propósito**: Integração de features
- **Proteções**:
  - Require PR reviews (mínimo 1 aprovação)
  - Require status checks
  - Dismiss stale reviews
- **Deploy**: Automático para staging

### 2. **Branches Temporárias**

#### `feature/*`
- **Nomenclatura**: `feature/ISSUE-ID-descricao-curta`
- **Exemplo**: `feature/23-ast-parser-implementation`
- **Origem**: `develop`
- **Destino**: `develop`
- **Responsável**: Developer individual ou dupla
- **Duração máxima**: 2 semanas

#### `bugfix/*`
- **Nomenclatura**: `bugfix/ISSUE-ID-descricao-bug`
- **Exemplo**: `bugfix/45-sql-injection-false-positive`
- **Origem**: `develop`
- **Destino**: `develop`
- **Duração máxima**: 3 dias

#### `hotfix/*`
- **Nomenclatura**: `hotfix/ISSUE-ID-critical-fix`
- **Exemplo**: `hotfix/67-api-authentication-bypass`
- **Origem**: `main`
- **Destino**: `main` E `develop`
- **Uso**: Apenas bugs críticos em produção

#### `release/*`
- **Nomenclatura**: `release/vX.Y.Z`
- **Exemplo**: `release/v1.2.0`
- **Origem**: `develop`
- **Destino**: `main` e `develop`
- **Uso**: Preparação de releases

#### `experiment/*`
- **Nomenclatura**: `experiment/ml-descricao`
- **Exemplo**: `experiment/ml-bert-fine-tuning`
- **Origem**: `develop`
- **Uso**: Experimentos de ML que podem não ir para produção
- **Destino**: PR para `develop` se bem-sucedido, ou simplesmente deletar

## 🔧 Configurações do GitHub

### 1. **Configurações do Repositório**

#### Settings > General
```yaml
Repository name: php-vulnerability-scanner
Description: ML-powered PHP vulnerability detection system
Topics: 
  - machine-learning
  - security
  - php
  - vulnerability-detection
  - azure
  - spring-boot
  - react
  - python

Features:
  ✅ Issues
  ✅ Projects
  ✅ Wiki
  ✅ Discussions

Pull Requests:
  ✅ Allow squash merging
  ✅ Allow merge commits
  ❌ Allow rebase merging
  ✅ Automatically delete head branches
  ✅ Suggest updating pull request branches
```

#### Settings > Branches (Protection Rules)

**Para `main`:**
```yaml
Branch name pattern: main

Protect matching branches:
  ✅ Require a pull request before merging
    ✅ Require approvals: 2
    ✅ Dismiss stale pull request approvals
    ✅ Require review from CODEOWNERS
    ✅ Restrict who can dismiss reviews

  ✅ Require status checks to pass
    Status checks:
      - ml-pipeline / test
      - ml-pipeline / train-validate
      - backend-pipeline / test
      - frontend-pipeline / test
      - security-scan
      - integration-tests
    ✅ Require branches to be up to date

  ✅ Require conversation resolution
  ✅ Require signed commits
  ✅ Include administrators
  ✅ Restrict who can push (apenas release managers)
```

**Para `develop`:**
```yaml
Branch name pattern: develop

Protect matching branches:
  ✅ Require a pull request before merging
    ✅ Require approvals: 1
    ✅ Dismiss stale pull request approvals

  ✅ Require status checks to pass
    Status checks:
      - ml-pipeline / test
      - backend-pipeline / test
      - frontend-pipeline / test
    
  ✅ Require conversation resolution
  ✅ Require linear history
```

### 2. **GitHub Projects (Kanban Board)**

Criar um projeto com as seguintes colunas:
```
📋 Backlog → 🏗️ To Do → 👨‍💻 In Progress → 👀 In Review → ✅ Done
```

**Automações:**
- Issues recém-criadas → Backlog
- PRs abertos → In Review
- Issues/PRs fechados → Done

### 3. **Labels Padronizadas**

```yaml
# Prioridade
- P0-critical    (cor: #FF0000)
- P1-high        (cor: #FF6B6B)
- P2-medium      (cor: #FFE66D)
- P3-low         (cor: #4ECDC4)

# Tipo
- type:feature   (cor: #0E7C86)
- type:bug       (cor: #D73502)
- type:hotfix    (cor: #FF0000)
- type:docs      (cor: #0075CA)
- type:refactor  (cor: #795548)
- type:test      (cor: #9C27B0)

# Área
- area:ml        (cor: #FBCA04)
- area:backend   (cor: #5319E7)
- area:frontend  (cor: #0052CC)
- area:infra     (cor: #006B75)
- area:security  (cor: #B60205)

# Status
- status:blocked    (cor: #D93F0B)
- status:on-hold    (cor: #F9D0C4)
- status:needs-info (cor: #C5DEF5)

# Esforço
- effort:1-easy     (cor: #C2E0C6)
- effort:2-medium   (cor: #FEF2C0)
- effort:3-hard     (cor: #F9D0C4)
- effort:5-complex  (cor: #E99695)

# Especiais
- good-first-issue  (cor: #7057FF)
- help-wanted       (cor: #008672)
- wontfix          (cor: #FFFFFF)
- duplicate        (cor: #CCCCCC)
```

### 4. **Issue Templates**

Criar em `.github/ISSUE_TEMPLATE/`:

#### bug_report.md
```markdown
---
name: Bug Report
about: Report a bug in the system
title: '[BUG] '
labels: 'type:bug'
assignees: ''
---

## 🐛 Bug Description
Clear and concise description of the bug.

## 📝 Steps to Reproduce
1. Go to '...'
2. Click on '...'
3. Submit code '...'
4. See error

## ✅ Expected Behavior
What should happen

## ❌ Actual Behavior
What actually happens

## 📸 Screenshots
If applicable

## 🔍 Environment
- Component: [ML/Backend/Frontend/Infra]
- Version: 
- Browser (if frontend):
- OS:

## 📎 Additional Context
Any other relevant information
```

#### feature_request.md
```markdown
---
name: Feature Request
about: Suggest a new feature
title: '[FEATURE] '
labels: 'type:feature'
assignees: ''
---

## 🎯 Feature Description
Clear description of the feature

## 💡 Motivation
Why is this feature needed?

## 📋 Acceptance Criteria
- [ ] Criterion 1
- [ ] Criterion 2
- [ ] Criterion 3

## 🎨 UI/UX Mockups
If applicable

## 🔗 Related Issues
Links to related issues/PRs
```

#### ml_experiment.md
```markdown
---
name: ML Experiment
about: Propose a new ML experiment
title: '[EXPERIMENT] '
labels: 'area:ml, type:feature'
assignees: ''
---

## 🧪 Experiment Objective
What are we trying to improve/test?

## 📊 Hypothesis
What do we expect to achieve?

## 🔬 Methodology
- Model architecture:
- Dataset:
- Metrics to track:
- Baseline to beat:

## ⏱️ Timeline
Estimated duration:

## 📈 Success Criteria
When is the experiment considered successful?
```

### 5. **Pull Request Template**

Criar `.github/pull_request_template.md`:

```markdown
## 🎯 Objetivo
Breve descrição do que este PR faz

## 🔗 Issue Relacionada
Closes #(issue number)

## 📝 Tipo de Mudança
- [ ] 🐛 Bug fix
- [ ] ✨ New feature
- [ ] 🔧 Refactoring
- [ ] 📚 Documentation
- [ ] 🧪 Tests
- [ ] 🚀 Performance

## ✅ Checklist
- [ ] Código segue os padrões do projeto
- [ ] Self-review realizado
- [ ] Testes adicionados/atualizados
- [ ] Documentação atualizada
- [ ] Sem warnings/errors no build
- [ ] Testado localmente

## 📊 Para PRs de ML
- [ ] Métricas comparadas com baseline
- [ ] Experimento logado no W&B
- [ ] Model card atualizado

## 📸 Screenshots (se aplicável)
Adicione screenshots para mudanças de UI

## 🔍 Como Testar
Passos para testar as mudanças:
1. 
2. 
3. 

## 💬 Notas Adicionais
Qualquer contexto adicional
```

### 6. **CODEOWNERS**

Criar `.github/CODEOWNERS`:

```
# Global owners (tech leads)
* @tech-lead-1 @tech-lead-2

# ML Engine
/ml-engine/ @ml-dev-1 @ml-dev-2
/data/ @ml-dev-1 @ml-dev-2
/scripts/ml/ @ml-dev-1 @ml-dev-2

# Backend
/backend/ @backend-dev-1 @backend-dev-2
/docker/backend/ @backend-dev-1 @devops-dev

# Frontend
/frontend/ @frontend-dev-1 @frontend-dev-2
/docker/frontend/ @frontend-dev-1 @devops-dev

# Infrastructure
/infrastructure/ @infra-dev-1 @infra-dev-2 @devops-dev
/docker/ @devops-dev
/.github/ @devops-dev @tech-lead-1

# Documentation
/docs/ @tech-lead-1 @tech-lead-2
*.md @tech-lead-1

# Security sensitive files
/backend/src/main/java/com/phpvulnscanner/security/ @tech-lead-1 @backend-dev-1
/configs/.env.example @tech-lead-1 @devops-dev
```

### 7. **GitHub Actions Secrets**

Configurar em Settings > Secrets and variables > Actions:

```yaml
Repository secrets:
  # Azure
  AZURE_SUBSCRIPTION_ID
  AZURE_CREDENTIALS
  AZURE_REGISTRY_URL
  AZURE_REGISTRY_USERNAME
  AZURE_REGISTRY_PASSWORD
  AZURE_KEYVAULT_URL
  
  # ML Tracking
  WANDB_API_KEY
  MLFLOW_TRACKING_URI
  
  # Code Quality
  SONAR_TOKEN
  CODECOV_TOKEN
  
  # Deploy
  PRODUCTION_URL
  STAGING_URL
  
  # Notifications
  SLACK_WEBHOOK_URL
  
Environment secrets:
  production:
    - PROD_DB_CONNECTION
    - PROD_API_KEY
  
  staging:
    - STAGING_DB_CONNECTION
    - STAGING_API_KEY
```

### 8. **Configurações de Segurança**

#### Settings > Security & analysis
```yaml
✅ Dependency graph
✅ Dependabot alerts
✅ Dependabot security updates
✅ Code scanning (CodeQL)
✅ Secret scanning
✅ Secret scanning push protection
```

#### Dependabot Configuration
Criar `.github/dependabot.yml`:

```yaml
version: 2
updates:
  # Python dependencies
  - package-ecosystem: "pip"
    directory: "/ml-engine"
    schedule:
      interval: "weekly"
    labels:
      - "dependencies"
      - "area:ml"
    
  # Maven dependencies
  - package-ecosystem: "maven"
    directory: "/backend"
    schedule:
      interval: "weekly"
    labels:
      - "dependencies"
      - "area:backend"
    
  # npm dependencies
  - package-ecosystem: "npm"
    directory: "/frontend"
    schedule:
      interval: "weekly"
    labels:
      - "dependencies"
      - "area:frontend"
    
  # GitHub Actions
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule:
      interval: "weekly"
    labels:
      - "dependencies"
      - "ci/cd"
```

## 📋 Workflow de Desenvolvimento

### 1. **Iniciando uma Nova Feature**
```bash
# Atualizar develop
git checkout develop
git pull origin develop

# Criar branch de feature
git checkout -b feature/ISSUE-ID-description

# Trabalhar na feature
git add .
git commit -m "feat: add AST parser for PHP vulnerability detection"

# Push e criar PR
git push origin feature/ISSUE-ID-description
```

### 2. **Convenção de Commits (Conventional Commits)**
```
feat: new feature
fix: bug fix
docs: documentation changes
style: formatting, missing semicolons, etc
refactor: code restructuring
test: adding tests
chore: maintenance tasks
perf: performance improvements
ci: CI/CD changes
```

### 3. **Code Review Checklist**
- [ ] Código segue padrões do projeto
- [ ] Testes cobrem casos principais
- [ ] Sem credenciais hardcoded
- [ ] Performance considerada
- [ ] Documentação atualizada
- [ ] Sem console.logs/prints desnecessários

## 🚀 Release Process

### 1. Criar Release Branch
```bash
git checkout -b release/v1.0.0 develop
```

### 2. Preparar Release
- Atualizar versões
- Atualizar CHANGELOG
- Testes finais

### 3. Merge para Main
```bash
# Via PR com 2 aprovações
```

### 4. Tag e Deploy
```bash
git tag -a v1.0.0 -m "Release version 1.0.0"
git push origin v1.0.0
```

## 📊 Métricas de Qualidade

### Objetivos do Time
- **Coverage de Testes**: >80%
- **Code Review Time**: <24h
- **Build Success Rate**: >95%
- **Deploy Frequency**: 2x por semana
- **MTTR**: <2h

### SLAs Internos
- PR Review: máximo 24h
- Bug crítico: fix em 4h
- Feature pequena: 3-5 dias
- Feature grande: 1-2 semanas