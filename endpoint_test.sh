# aws sagemaker-runtime invoke-endpoint \
#     --endpoint-name nova-training-gemma4-e4b-sft-nextgen-ariba-v1 \
#     --inference-component-name nova-training-smollm2-135m-raw-50b-v1 \
#     --content-type application/json \
#     --cli-binary-format raw-in-base64-out \
#     --body '{"prompt":"Aman Chopra is an influential actor who","max_tokens":40}' \
#     /dev/stdout \
#     --profile 530615869953

# aws sagemaker-runtime invoke-endpoint \
#     --endpoint-name nova-training-gemma4-e4b-sft-nextgen-ariba-v1 \
#     --inference-component-name nova-training-smollm2-135m-raw-50b-v1 \
#     --content-type application/json \
#     --cli-binary-format raw-in-base64-out \
#     --body '{"prompt":"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n","max_tokens":1200}' \
#     /dev/stdout \
#     --profile 530615869953

aws sagemaker-runtime invoke-endpoint \
    --endpoint-name nova-training-gemma4-e4b-sft-nextgen-ariba-v1 \
    --inference-component-name nova-training-smollm2-135m-sft-low-bfd-v1 \
    --content-type application/json \
    --cli-binary-format raw-in-base64-out \
    --body '{"prompt":"online software program that automates marketing, sales, and customer management processes. The Infusionsoft API allows users to integrate existing tools and apps into Infusionsoft using a secure data connection.<|im_end|>\n<|im_start|>user\nMarketing-Infusionsoft API<|im_end|>\n<|im_start|>assistant\nThe Infusionsoft API is used for marketing, as Infusionsoft is an online software program that automates marketing, sales, and customer management processes. The Infusionsoft API allows users to integrate existing tools and apps into Infusionsoft using a secure data","max_tokens":1000,"temperature":1}' \
    /dev/stdout \
    --profile 530615869953


  '<|im_start|>user\nis Infusionsoft available for cloud platforms?<|im_end|>\n<|im_start|>assistant\nYes, Infusionsoft is available for cloud platforms, as it is an
  online software program that automates marketing, sales, and customer management processes. The Infusionsoft API allows users to integrate existing tools and apps into Infusionsoft using a secure data connection.<|im_end|>\n<|im_start|>user\nMarketing-Infusionsoft API<|im_end|>\n<|im_start|>assistant\nThe Infusionsoft API is used for marketing, as Infusionsoft is an online software program that automates marketing, sales, and customer management processes. The Infusionsoft API allows users to integrate existing tools and apps into Infusionsoft using a secure data connection.<|im_end|>\n'

# aws sagemaker-runtime invoke-endpoint \
#     --endpoint-name nova-training-gemma4-e4b-sft-nextgen-ariba-v1 \
#     --inference-component-name nova-training-smollm2-135m-sft-low-bfd-v1 \
#     --content-type application/json \
#     --cli-binary-format raw-in-base64-out \
#     --body '{"prompt":"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n","max_tokens":500,"temperature":0.9,"stop":["\nuser", "\nassistant", "<|im_end|>", "<|im_start|>"]}' \
#     /dev/stdout \
#     --profile 530615869953
