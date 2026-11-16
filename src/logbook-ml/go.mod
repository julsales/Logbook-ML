// A linha de comando logbook-ml usa pacotes internal/ do Logbook e só compila
// dentro do módulo do app: use src/logbook-ml/build.sh (ou o src/Dockerfile).
// Este go.mod só a separa do módulo da raiz.
module logbook-ml-cli

go 1.26
