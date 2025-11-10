#!/bin/bash

# ============================================
# Script de Configuração Automatizada do GitHub
# Para o projeto PHP Vulnerability Scanner
# ============================================

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🚀 Iniciando configuração do repositório GitHub${NC}"

# Verificar se gh está instalado
if ! command -v gh &> /dev/null; then
    echo -e "${RED}❌ GitHub CLI não está instalado. Instale em: https://cli.github.com/${NC}"
    exit 1
fi

# Verificar autenticação
if ! gh auth status &> /dev/null; then
    echo -e "${YELLOW}⚠️ Você precisa autenticar primeiro${NC}"
    gh auth login
fi

# Nome do repositório
REPO="php-vulnerability-scanner"
OWNER=$(gh api user --jq .login)

echo -e "${GREEN}📝 Configurando repositório: $OWNER/$REPO${NC}"

# ============================================
# 1. CRIAR LABELS
# ============================================
echo -e "${YELLOW}🏷️ Criando labels...${NC}"

# Deletar labels padrão
gh label delete "bug" --yes 2>/dev/null
gh label delete "documentation" --yes 2>/dev/null
gh label delete "duplicate" --yes 2>/dev/null
gh label delete "enhancement" --yes 2>/dev/null
gh label delete "good first issue" --yes 2>/dev/null
gh label delete "help wanted" --yes 2>/dev/null
gh label delete "invalid" --yes 2>/dev/null
gh label delete "question" --yes 2>/dev/null
gh label delete "wontfix" --yes 2>/dev/null

# Criar novas labels

# Prioridade
gh label create "P0-critical" --description "Precisa atenção imediata" --color "FF0000"
gh label create "P1-high" --description "Alta prioridade" --color "FF6B6B"
gh label create "P2-medium" --description "Prioridade média" --color "FFE66D"
gh label create "P3-low" --description "Baixa prioridade" --color "4ECDC4"

# Tipo
gh label create "type:feature" --description "Nova funcionalidade" --color "0E7C86"
gh label create "type:bug" --description "Algo não está funcionando" --color "D73502"
gh label create "type:hotfix" --description "Correção urgente em produção" --color "FF0000"
gh label create "type:docs" --description "Melhorias na documentação" --color "0075CA"
gh label create "type:refactor" --description "Refatoração de código" --color "795548"
gh label create "type:test" --description "Adição ou correção de testes" --color "9C27B0"

# Área
gh label create "area:ml" --description "Machine Learning" --color "FBCA04"
gh label create "area:backend" --description "Backend/API" --color "5319E7"
gh label create "area:frontend" --description "Frontend/UI" --color "0052CC"
gh label create "area:infra" --description "Infraestrutura/DevOps" --color "006B75"
gh label create "area:security" --description "Segurança" --color "B60205"

# Status
gh label create "status:blocked" --description "Bloqueado por dependência" --color "D93F0B"
gh label create "status:on-hold" --description "Em espera" --color "F9D0C4"
gh label create "status:needs-info" --description "Precisa mais informações" --color "C5DEF5"

# Esforço
gh label create "effort:1-easy" --description "Menos de 1 dia" --color "C2E0C6"
gh label create "effort:2-medium" --description "1-3 dias" --color "FEF2C0"
gh label create "effort:3-hard" --description "3-5 dias" --color "F9D0C4"
gh label create "effort:5-complex" --description "Mais de 5 dias" --color "E99695"

# Especiais
gh label create "good-first-issue" --description "Boa para iniciantes" --color "7057FF"
gh label create "help-wanted" --description "Precisamos de ajuda" --color "008672"
gh label create "dependencies" --description "Atualização de dependências" --color "0366D6"

echo -e "${GREEN}✅ Labels criadas${NC}"

# ============================================
# 2. CRIAR MILESTONES
# ============================================
echo -e "${YELLOW}📍 Criando milestones...${NC}"

gh api repos/$OWNER/$REPO/milestones \
  --method POST \
  -f title="MVP - v0.1.0" \
  -f description="Primeira versão funcional com detecção básica" \
  -f due_on="2025-06-01T00:00:00Z"

gh api repos/$OWNER/$REPO/milestones \
  --method POST \
  -f title="Beta - v0.5.0" \
  -f description="Versão beta com todas vulnerabilidades principais" \
  -f due_on="2025-12-01T00:00:00Z"

gh api repos/$OWNER/$REPO/milestones \
  --method POST \
  -f title="Release - v1.0.0" \
  -f description="Versão final para apresentação" \
  -f due_on="2026-06-01T00:00:00Z"

echo -e "${GREEN}✅ Milestones criados${NC}"

# ============================================
# 3. CONFIGURAR BRANCH PROTECTION
# ============================================
echo -e "${YELLOW}🔒 Configurando proteção de branches...${NC}"

# Criar branch develop se não existir
git checkout -b develop 2>/dev/null
git push origin develop 2>/dev/null

# Proteção para main
gh api repos/$OWNER/$REPO/branches/main/protection \
  --method PUT \
  --field required_status_checks='{"strict":true,"contexts":["ml-pipeline / test","backend-pipeline / test","frontend-pipeline / test"]}' \
  --field enforce_admins=true \
  --field required_pull_request_reviews='{"required_approving_review_count":2,"dismiss_stale_reviews":true,"require_code_owner_reviews":true}' \
  --field restrictions=null \
  --field allow_force_pushes=false \
  --field allow_deletions=false \
  --field required_conversation_resolution=true

# Proteção para develop
gh api repos/$OWNER/$REPO/branches/develop/protection \
  --method PUT \
  --field required_status_checks='{"strict":false,"contexts":["ml-pipeline / test","backend-pipeline / test","frontend-pipeline / test"]}' \
  --field enforce_admins=false \
  --field required_pull_request_reviews='{"required_approving_review_count":1,"dismiss_stale_reviews":true}' \
  --field restrictions=null \
  --field allow_force_pushes=false \
  --field allow_deletions=false \
  --field required_conversation_resolution=true

echo -e "${GREEN}✅ Proteção de branches configurada${NC}"

# ============================================
# 4. CRIAR PROJETO (KANBAN BOARD)
# ============================================
echo -e "${YELLOW}📋 Criando projeto Kanban...${NC}"

PROJECT_ID=$(gh api graphql -f query='
  mutation {
    createProjectV2(
      input: {
        ownerId: "'$(gh api user --jq .node_id)'"
        title: "PHP Vulnerability Scanner - Development"
        shortDescription: "Quadro Kanban para gerenciamento do desenvolvimento"
      }
    ) {
      projectV2 {
        id
      }
    }
  }
' --jq .data.createProjectV2.projectV2.id)

echo -e "${GREEN}✅ Projeto criado com ID: $PROJECT_ID${NC}"

# ============================================
# 5. CRIAR ISSUES INICIAIS
# ============================================
echo -e "${YELLOW}📝 Criando issues iniciais...${NC}"

# ML Issues
gh issue create \
  --title "[ML] Implementar parser AST para PHP" \
  --body "Desenvolver parser para converter código PHP em AST usando tree-sitter" \
  --label "area:ml,type:feature,P1-high,effort:3-hard" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[ML] Configurar ambiente W&B e MLflow" \
  --body "Setup inicial do tracking de experimentos" \
  --label "area:ml,type:feature,P1-high,effort:2-medium" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[ML] Implementar detector de SQL Injection" \
  --body "Criar primeiro detector de vulnerabilidade" \
  --label "area:ml,type:feature,P0-critical,effort:3-hard" \
  --milestone "MVP - v0.1.0"

# Backend Issues
gh issue create \
  --title "[Backend] Setup inicial Spring Boot" \
  --body "Configurar projeto Spring Boot com estrutura base" \
  --label "area:backend,type:feature,P1-high,effort:2-medium" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[Backend] Implementar autenticação JWT" \
  --body "Sistema de autenticação com tokens JWT" \
  --label "area:backend,type:feature,P1-high,effort:3-hard" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[Backend] Integração com Azure Key Vault" \
  --body "Configurar integração segura com Azure Key Vault" \
  --label "area:backend,area:security,type:feature,P1-high,effort:2-medium" \
  --milestone "MVP - v0.1.0"

# Frontend Issues
gh issue create \
  --title "[Frontend] Setup inicial React + TypeScript" \
  --body "Configurar projeto React com TypeScript e ferramentas" \
  --label "area:frontend,type:feature,P1-high,effort:1-easy" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[Frontend] Implementar editor de código PHP" \
  --body "Integrar Monaco Editor ou CodeMirror para edição de PHP" \
  --label "area:frontend,type:feature,P0-critical,effort:3-hard" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[Frontend] Design do dashboard de resultados" \
  --body "Criar interface para visualização de vulnerabilidades detectadas" \
  --label "area:frontend,type:feature,P1-high,effort:3-hard" \
  --milestone "MVP - v0.1.0"

# Infra Issues
gh issue create \
  --title "[Infra] Configurar Terraform para Azure" \
  --body "Setup inicial da infraestrutura como código" \
  --label "area:infra,type:feature,P1-high,effort:3-hard" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[Infra] Setup AKS cluster" \
  --body "Configurar Azure Kubernetes Service" \
  --label "area:infra,type:feature,P1-high,effort:3-hard" \
  --milestone "MVP - v0.1.0"

gh issue create \
  --title "[Infra] Configurar CI/CD pipelines" \
  --body "Implementar pipelines de CI/CD com GitHub Actions" \
  --label "area:infra,type:feature,P0-critical,effort:3-hard" \
  --milestone "MVP - v0.1.0"

echo -e "${GREEN}✅ Issues iniciais criadas${NC}"

# ============================================
# 6. CRIAR WIKI INICIAL
# ============================================
echo -e "${YELLOW}📚 Criando páginas Wiki...${NC}"

# Clonar wiki
git clone https://github.com/$OWNER/$REPO.wiki.git wiki-temp 2>/dev/null

cd wiki-temp

# Criar Home.md
cat > Home.md << 'EOF'
# PHP Vulnerability Scanner Wiki

## 📚 Documentação do Projeto

### Para Desenvolvedores
- [[Setup do Ambiente]]
- [[Arquitetura do Sistema]]
- [[Guia de Contribuição]]
- [[Padrões de Código]]

### Machine Learning
- [[Modelo Híbrido AST + Transformer]]
- [[Experimentos e Resultados]]
- [[Dataset e Augmentation]]

### API Documentation
- [[Endpoints da API]]
- [[Autenticação]]
- [[Rate Limiting]]

### Deployment
- [[Azure Setup]]
- [[Kubernetes Configuration]]
- [[Monitoring e Logs]]

## 🔗 Links Úteis
- [Projeto no GitHub](https://github.com/$OWNER/$REPO)
- [Board Kanban](https://github.com/$OWNER/$REPO/projects/1)
- [W&B Dashboard](https://wandb.ai/$OWNER/php-vulnerability-scanner)
EOF

# Criar Setup do Ambiente
cat > Setup-do-Ambiente.md << 'EOF'
# Setup do Ambiente de Desenvolvimento

## Pré-requisitos
- Python 3.10+
- Java 17
- Node.js 18+
- Docker
- Azure CLI
- GitHub CLI

## Setup Rápido
```bash
# Clone o repositório
git clone https://github.com/$OWNER/$REPO.git
cd $REPO

# Configure o ambiente
make setup

# Rode em desenvolvimento
make dev
```
EOF

git add .
git commit -m "Initial wiki setup"
git push origin master 2>/dev/null

cd ..
rm -rf wiki-temp

echo -e "${GREEN}✅ Wiki configurada${NC}"

# ============================================
# 7. CONFIGURAR WEBHOOKS (OPCIONAL)
# ============================================
echo -e "${YELLOW}🔔 Configurando webhooks...${NC}"

# Se tiver Slack webhook
if [ ! -z "$SLACK_WEBHOOK_URL" ]; then
    gh api repos/$OWNER/$REPO/hooks \
      --method POST \
      --field name="web" \
      --field active=true \
      --field events='["push","pull_request","issues","issue_comment"]' \
      --field config="{\"url\":\"$SLACK_WEBHOOK_URL\",\"content_type\":\"json\"}"
    
    echo -e "${GREEN}✅ Webhook do Slack configurado${NC}"
fi

# ============================================
# RESUMO FINAL
# ============================================
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}✅ Configuração concluída com sucesso!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "📋 Próximos passos:"
echo -e "  1. Adicionar membros do time ao repositório"
echo -e "  2. Configurar secrets no GitHub (Settings > Secrets)"
echo -e "  3. Atualizar CODEOWNERS com os usernames corretos"
echo -e "  4. Fazer primeiro commit na branch develop"
echo ""
echo -e "🔗 Links importantes:"
echo -e "  Repositório: https://github.com/$OWNER/$REPO"
echo -e "  Issues: https://github.com/$OWNER/$REPO/issues"
echo -e "  Projects: https://github.com/$OWNER/$REPO/projects"
echo -e "  Wiki: https://github.com/$OWNER/$REPO/wiki"