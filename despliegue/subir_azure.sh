#!/bin/sh
# Publica el buscador en Azure Container Apps. Antes: az login (Azure for Students) y Docker Desktop abierto.
#   sh despliegue/subir_azure.sh                 (desde la carpeta codigo/)
# La primera vez crea todo; después solo reconstruye la imagen y actualiza la app.
# Escala a cero: sin visitas no cobra CPU, pero la primera visita tras un rato espera ~1 min.
set -e
RG=${RG:-buscador-rg}
# Azure for Students solo permite chilecentral, brazilsouth y 3 de EE. UU./NZ; chilecentral no tiene az acr build.
LOC=${LOC:-brazilsouth}
ACR=${ACR:-buscadormineroforestalbr}   # nombre del registro: único en todo Azure, solo letras y números
APP=${APP:-buscador}
ENV=${ENV:-buscador-env}
TAG=$(date +%Y%m%d%H%M)

az provider register -n Microsoft.App --wait
az provider register -n Microsoft.ContainerRegistry --wait
az group show -n "$RG" -o none 2>/dev/null || az group create -n "$RG" -l "$LOC" -o none
az acr show -n "$ACR" -o none 2>/dev/null || az acr create -n "$ACR" -g "$RG" -l "$LOC" --sku Basic --admin-enabled true -o none
# Azure for Students no permite az acr build (TasksOperationsNotAllowed): se construye con Docker local y se sube.
IMG="$ACR.azurecr.io/$APP:$TAG"
docker build -t "$IMG" -f despliegue/Dockerfile .
az acr login -n "$ACR"
docker push "$IMG"
if az containerapp show -n "$APP" -g "$RG" -o none 2>/dev/null; then
  az containerapp update -n "$APP" -g "$RG" --image "$IMG" -o none
else
  # --logs-destination none: sin Log Analytics, que cobra aparte
  az containerapp env show -n "$ENV" -g "$RG" -o none 2>/dev/null \
    || az containerapp env create -n "$ENV" -g "$RG" -l "$LOC" --logs-destination none -o none
  az containerapp create -n "$APP" -g "$RG" --environment "$ENV" --image "$IMG" \
    --registry-server "$ACR.azurecr.io" --target-port 7860 --ingress external \
    --cpu 1.5 --memory 3Gi --min-replicas 0 --max-replicas 1 -o none
fi
echo "listo: https://$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
