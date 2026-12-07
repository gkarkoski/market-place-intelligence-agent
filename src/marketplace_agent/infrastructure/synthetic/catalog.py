"""Fictional Brazilian catalog and reusable business text templates."""

# The catalog models comparable specifications, with reference prices in BRL.
CATALOG = (
    ("electronics", "Eletrônicos", 200, (
        ("Celular Atlas A5 128 GB", 950), ("Monitor Nuvem 24 polegadas Full HD", 550),
        ("Fone sem fio Vértice V2", 220),
    ), ("Leitor digital Ipê 8 polegadas", 730)),
    ("home", "Casa e decoração", 170, (
        ("Cadeira giratória Cedro", 490), ("Mesa dobrável Ateliê 120 cm", 640),
        ("Luminária de piso Brisa", 180),
    ), ("Estante modular Jatobá 6 nichos", 590)),
    ("fashion", "Moda e acessórios", 145, (
        ("Tênis Passo Leve número 39", 210), ("Jaqueta de sarja Horizonte tamanho M", 190),
        ("Mochila urbana Trilha 20 L", 145),
    ), None),
    ("sports", "Esportes e lazer", 125, (
        ("Bicicleta Serra aro 29 quadro M", 1350), ("Kit halteres Forma 2 x 5 kg", 125),
        ("Patins Deslize número 37", 310),
    ), ("Prancha de equilíbrio Ginga", 260)),
    ("books", "Livros e papelaria", 105, (
        ("Box Contos da Serra, 3 volumes", 110), ("Guia ilustrado de botânica Candeia", 75),
        ("Kit desenho Grafite, 24 peças", 55),
    ), None),
    ("tools", "Ferramentas", 100, (
        ("Furadeira Oficina 650 W 127 V", 340), ("Jogo de chaves Engrenagem 32 peças", 160),
        ("Lixadeira Plana 240 W 127 V", 290),
    ), None),
    ("toys", "Brinquedos", 90, (
        ("Jogo de tabuleiro Expedição do Vale", 130), ("Kit blocos Constrói 240 peças", 155),
        ("Quebra-cabeça Mapa das Ilhas, 1.000 peças", 85),
    ), None),
    ("instruments", "Instrumentos musicais", 65, (
        ("Violão acústico Araucária modelo A1", 590), ("Teclado Som do Vale 61 teclas", 780),
        ("Pedal de efeitos Tom Claro P2", 315),
    ), ("Cavaquinho Estação modelo C3", 440)),
)

REGIONS = ("São Paulo (SP)", "Curitiba (PR)", "Recife (PE)", "Belo Horizonte (MG)", "Brasília (DF)")

TITLES = (
    "{product} · {condition}", "Vendo {product}", "{product} para retirada",
    "{product}, veja as fotos", "Oportunidade: {product}",
    "{product} disponível em {region}", "{product} | {condition}",
    "Estou anunciando {product}",
)

DESCRIPTIONS = (
    "Anuncio {product}. A condição é {condition}. Posso mandar mais detalhes pelo chat.",
    "Tenho {product} em {region}. Item {condition}; combinamos a retirada no chat.",
    "Segue meu anúncio de {product}. Dá para conferir o estado e tirar dúvidas antes de fechar.",
    "Disponível: {product}, condição {condition}. Se quiser mais fotos, pode chamar por aqui.",
    "Estou oferecendo {product} na região de {region}. Aceito conversar sobre o valor.",
    "Item {condition} da linha {product}. Posso confirmar as medidas e o que acompanha.",
    "Reservei um horário para retirada em {region}. Anúncio de {product}, {condition}.",
    "{product} disponível. Prefiro combinar pelo chat e mostrar o item antes da entrega.",
    "Vendo {product}. Estado informado: {condition}. Posso responder sobre a retirada hoje à noite.",
    "Este é o anúncio de {product}. Se precisar, explico a condição e mando fotos de perto.",
)

SHORT_DESCRIPTIONS = ("Disponível.", "Chama no chat.", "Ainda tenho.", "Retirada a combinar.")

BUYER_MESSAGES = (
    "Oi! Você ainda tem {product}?", "Boa tarde, dá pra ver mais fotos de {product}?",
    "Olá! Pode confirmar o estado?", "Bom dia, em qual região dá pra retirar?",
    "Oi, você consegue entregar ou é só retirada?", "Tem como combinar o pagamento na hora?",
    "Vi o anúncio de {product}. O que vem junto?", "O preço de {product} ainda é o do anúncio?",
    "Boa noite! Pode me contar mais sobre {product}?", "Tem disponibilidade neste fim de semana?",
)

SELLER_MESSAGES = (
    "Oi, tenho sim! Dá pra combinar por aqui.", "Boa tarde! Posso mandar fotos pelo chat.",
    "Olá! Está disponível. Você prefere retirar em que horário?", "Oi! Valeu pelo interesse.",
    "Posso confirmar os detalhes aqui pelo chat.", "Boa noite! A gente pode combinar amanhã.",
    "Olá, o valor anunciado continua valendo.", "Posso mostrar o item na retirada, tudo bem?",
)

BUYER_FOLLOW_UPS = (
    "Combinado, obrigado!", "Beleza, vou conferir os horários.", "Pode ser. Te aviso pelo chat.",
    "Fechado, podemos conversar mais tarde.", "Valeu! Vou analisar aqui e te retorno.",
)
