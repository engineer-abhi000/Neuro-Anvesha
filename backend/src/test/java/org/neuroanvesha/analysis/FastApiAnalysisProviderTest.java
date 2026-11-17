package org.neuroanvesha.analysis;

import java.io.IOException;
import java.net.SocketTimeoutException;
import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.*;
import static org.springframework.test.web.client.response.MockRestResponseCreators.*;

class FastApiAnalysisProviderTest {
    private static final byte[] IMAGE = new byte[] {1, 2, 3, 4};
    private static final UUID MODEL_VERSION_ID = UUID.fromString("b8c6111a-9061-4a62-938a-d4d32b56798b");
    private RestClient.Builder builder;
    private MockRestServiceServer server;
    private FastApiAnalysisProvider provider;

    @BeforeEach
    void setUp() {
        builder = RestClient.builder();
        server = MockRestServiceServer.bindTo(builder).build();
        provider = new FastApiAnalysisProvider(builder.build(), "http://ai-service/");
    }

    @Test
    void postsRawPngBytesAndValidatesSuccessfulResponse() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header("Content-Type", "image/png"))
                .andExpect(header("X-Model-Version-Id", MODEL_VERSION_ID.toString()))
                .andExpect(content().bytes(IMAGE))
                .andRespond(withSuccess(validResponse(), MediaType.APPLICATION_JSON));

        PredictionResponse result = provider.classify(input("image/png", "resnet18", canonicalMapping()));
        assertEquals("meningioma", result.predictedClass());
        assertEquals(0.7, result.confidence(), 1e-9);
        assertEquals(4, result.classScores().size());
        server.verify();
    }

    @Test
    void mapsUnavailableCheckpoint503ToUnavailable() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withStatus(org.springframework.http.HttpStatus.SERVICE_UNAVAILABLE));
        assertThrows(AnalysisUnavailableException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void mapsFastApiIdentityConflictToSafeIdentityFailure() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withStatus(org.springframework.http.HttpStatus.CONFLICT));
        assertThrows(AnalysisModelIdentityException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void mapsConnectionFailureToUnavailable() throws Exception {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withException(new IOException("controlled connection failure")));
        assertThrows(AnalysisUnavailableException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void mapsReadTimeoutToUnavailable() throws Exception {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withException(new SocketTimeoutException("controlled timeout")));
        assertThrows(AnalysisUnavailableException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsInvalidArchitectureAndProbabilityResponses() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withSuccess(validResponse().replace("resnet18", "mobilenet_v3_small"), MediaType.APPLICATION_JSON));
        assertThrows(AnalysisProviderResponseException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsInternallyInconsistentProbabilities() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withSuccess(validResponse().replace("\"confidence\":0.7", "\"confidence\":0.6"), MediaType.APPLICATION_JSON));
        assertThrows(AnalysisProviderResponseException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsInvalidJsonResponse() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withSuccess("{\"predictedClass\":\"glioma\"}", MediaType.APPLICATION_JSON));
        assertThrows(RuntimeException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsMissingOrIncorrectIdentityInFastApiResponse() {
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withSuccess(validResponse().replace(",\"modelVersionId\":\"" + MODEL_VERSION_ID + "\"", ""), MediaType.APPLICATION_JSON));
        assertThrows(AnalysisModelIdentityException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();

        setUp();
        server.expect(requestTo("http://ai-service/api/v1/predictions"))
                .andRespond(withSuccess(validResponse().replace(MODEL_VERSION_ID.toString(), UUID.randomUUID().toString()), MediaType.APPLICATION_JSON));
        assertThrows(AnalysisModelIdentityException.class,
                () -> provider.classify(input("image/jpeg", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsMissingExpectedIdentityBeforeCallingFastApi() {
        assertThrows(AnalysisModelIdentityException.class,
                () -> provider.classify(inputWithIdentity("image/jpeg", null, "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsDicomBeforeMakingHttpRequest() {
        assertThrows(AnalysisUnsupportedInputException.class,
                () -> provider.classify(input("application/dicom", "resnet18", canonicalMapping())));
        server.verify();
    }

    @Test
    void rejectsModelClassMappingMismatchBeforeMakingHttpRequest() {
        assertThrows(AnalysisProviderResponseException.class,
                () -> provider.classify(input("image/png", "resnet18", Map.of("glioma", "1"))));
        server.verify();
    }

    private static AnalysisInferenceInput input(String mime, String architecture, Map<String,String> mapping) {
        return inputWithIdentity(mime, MODEL_VERSION_ID, architecture, mapping);
    }

    private static AnalysisInferenceInput inputWithIdentity(String mime, UUID modelVersionId, String architecture, Map<String,String> mapping) {
        return new AnalysisInferenceInput(IMAGE, mime, modelVersionId, architecture, mapping);
    }

    private static Map<String,String> canonicalMapping() {
        return Map.of("glioma", "0", "meningioma", "1", "pituitary_tumor", "2", "no_tumor", "3");
    }

    private static String validResponse() {
        return """
                {"predictedClass":"meningioma","confidence":0.7,"classScores":[
                  {"class":"glioma","score":0.1},
                  {"class":"meningioma","score":0.7},
                  {"class":"pituitary_tumor","score":0.1},
                  {"class":"no_tumor","score":0.1}],"modelName":"resnet18","modelVersionId":"b8c6111a-9061-4a62-938a-d4d32b56798b"}
                """;
    }
}
