package org.neuroanvesha.analysis;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import org.springframework.boot.autoconfigure.condition.ConditionalOnExpression;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;

@ConfigurationProperties(prefix = "neuroanvesha.ai-service")
record AiServiceProperties(String baseUrl, Duration connectTimeout, Duration readTimeout) {
    AiServiceProperties {
        connectTimeout = connectTimeout == null ? Duration.ofSeconds(2) : connectTimeout;
        readTimeout = readTimeout == null ? Duration.ofSeconds(60) : readTimeout;
    }
}

@Configuration(proxyBeanMethods = false)
@EnableConfigurationProperties(AiServiceProperties.class)
class FastApiAnalysisProviderConfiguration {
    @Bean
    @ConditionalOnExpression("'${neuroanvesha.ai-service.base-url:}'.trim().length() > 0")
    @ConditionalOnMissingBean(AnalysisProvider.class)
    AnalysisProvider fastApiAnalysisProvider(AiServiceProperties properties) {
        SimpleClientHttpRequestFactory requestFactory = new SimpleClientHttpRequestFactory();
        requestFactory.setConnectTimeout(properties.connectTimeout());
        requestFactory.setReadTimeout(properties.readTimeout());
        return new FastApiAnalysisProvider(RestClient.builder().requestFactory(requestFactory).build(), properties.baseUrl());
    }

    @Bean
    @ConditionalOnMissingBean(AnalysisProvider.class)
    AnalysisProvider unavailableAnalysisProvider() { return new UnconfiguredAnalysisProvider(); }
}

/** Calls the configured FastAPI raw-image endpoint and validates its complete result contract. */
final class FastApiAnalysisProvider implements AnalysisProvider {
    static final List<String> CANONICAL_CLASSES = List.of("glioma", "meningioma", "pituitary_tumor", "no_tumor");
    private static final Map<String,String> CANONICAL_MAPPING = Map.of(
            "glioma", "0", "meningioma", "1", "pituitary_tumor", "2", "no_tumor", "3");

    private final RestClient client;
    private final String baseUrl;

    FastApiAnalysisProvider(RestClient client, String baseUrl) {
        this.client = client;
        this.baseUrl = baseUrl.replaceAll("/+$", "");
    }

    @Override
    public PredictionResponse classify(AnalysisInferenceInput input) {
        if (input.modelVersionId() == null) {
            throw new AnalysisModelIdentityException("Expected model-version identity is required.");
        }
        MediaType contentType = switch (input.mimeType()) {
            case "image/jpeg" -> MediaType.IMAGE_JPEG;
            case "image/png" -> MediaType.IMAGE_PNG;
            case "application/dicom" -> throw new AnalysisUnsupportedInputException("DICOM inference is not supported; provide a JPEG or PNG image.");
            default -> throw new AnalysisUnsupportedInputException("This image format is not supported for inference; provide a JPEG or PNG image.");
        };
        validateExpectedModel(input);
        if (input.imageBytes() == null || input.imageBytes().length == 0) {
            throw new AnalysisProviderResponseException("Stored image is empty.");
        }

        try {
            FastApiPrediction response = client.post()
                    .uri(baseUrl + "/api/v1/predictions")
                    .header("X-Model-Version-Id", input.modelVersionId().toString())
                    .contentType(contentType)
                    .body(input.imageBytes())
                    .retrieve()
                    .body(FastApiPrediction.class);
            return validateResponse(response, input.architecture(), input.modelVersionId());
        } catch (RestClientResponseException ex) {
            if (ex.getStatusCode().value() == 415) throw new AnalysisUnsupportedInputException("This image format is not supported for inference; provide a valid JPEG or PNG image.");
            if (ex.getStatusCode().value() == 409) throw new AnalysisModelIdentityException("Loaded inference checkpoint does not match the selected model version.");
            if (ex.getStatusCode().value() == 503 || ex.getStatusCode().is5xxServerError() || ex.getStatusCode().value() == 429) {
                throw new AnalysisUnavailableException();
            }
            throw new AnalysisProviderResponseException("Inference service rejected the request.");
        } catch (ResourceAccessException ex) {
            throw new AnalysisUnavailableException();
        }
    }

    private void validateExpectedModel(AnalysisInferenceInput input) {
        if (!Set.of("mobilenet_v3_small", "efficientnet_b0", "resnet18").contains(input.architecture())
                || !CANONICAL_MAPPING.equals(input.classMapping())) {
            throw new AnalysisProviderResponseException("Registered model metadata is incompatible with the inference contract.");
        }
    }

    private PredictionResponse validateResponse(FastApiPrediction response, String expectedArchitecture, UUID expectedModelVersionId) {
        if (response == null || response.modelVersionId() == null || !expectedModelVersionId.equals(response.modelVersionId())) {
            throw new AnalysisModelIdentityException("Returned inference model identity does not match the selected model version.");
        }
        if (response.predictedClass() == null || response.classScores() == null
                || !expectedArchitecture.equals(response.modelName())
                || !CANONICAL_CLASSES.contains(response.predictedClass())
                || !Double.isFinite(response.confidence()) || response.confidence() < 0 || response.confidence() > 1
                || response.classScores().size() != CANONICAL_CLASSES.size()) {
            throw new AnalysisProviderResponseException("Inference service returned an invalid response.");
        }
        double sum = 0;
        double max = -1;
        String maxClass = null;
        for (int i = 0; i < CANONICAL_CLASSES.size(); i++) {
            FastApiClassScore item = response.classScores().get(i);
            if (item == null || !CANONICAL_CLASSES.get(i).equals(item.classLabel()) || !Double.isFinite(item.score())
                    || item.score() < 0 || item.score() > 1) {
                throw new AnalysisProviderResponseException("Inference service returned invalid class scores.");
            }
            sum += item.score();
            if (item.score() > max) { max = item.score(); maxClass = item.classLabel(); }
        }
        if (Math.abs(sum - 1.0) > 1e-4 || !response.predictedClass().equals(maxClass)
                || Math.abs(response.confidence() - max) > 1e-4) {
            throw new AnalysisProviderResponseException("Inference service returned inconsistent probabilities.");
        }
        return new PredictionResponse(response.predictedClass(), response.confidence(), response.classScores().stream()
                .map(score -> new ClassScore(score.classLabel(), score.score())).toList());
    }
}

record FastApiPrediction(String predictedClass, double confidence,
                         @JsonProperty("classScores") List<FastApiClassScore> classScores,
                         String modelName, UUID modelVersionId) {}
record FastApiClassScore(@JsonProperty("class") String classLabel, double score) {}
class AnalysisProviderResponseException extends RuntimeException {
    AnalysisProviderResponseException(String message) { super(message); }
}
