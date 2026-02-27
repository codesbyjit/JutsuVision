using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using WebSocketSharp;

public class JutsuReceiver : MonoBehaviour
{
    [Header("WebSocket Settings")]
    [SerializeField] private string wsUrl = "ws://localhost:8080";
    [SerializeField] private bool autoReconnect = true;
    [SerializeField] private float reconnectInterval = 3f;

    [Header("Particle Effects")]
    [SerializeField] private ParticleSystem fireballEffect;
    [SerializeField] private ParticleSystem lightningEffect;
    [SerializeField] private ParticleSystem waterDragonEffect;
    [SerializeField] private ParticleSystem shadowCloneEffect;
    [SerializeField] private ParticleSystem fireTornadoEffect;
    [SerializeField] private ParticleSystem stormDragonEffect;

    [Header("UI")]
    [SerializeField] private UnityEngine.UI.Text statusText;
    [SerializeField] private UnityEngine.UI.Image chakraBar;

    private WebSocket ws;
    private bool isConnected = false;
    private float currentChakra = 100f;
    private float maxChakra = 100f;
    private float chakraRegenRate = 5f;

    private Dictionary<string, ParticleSystem> jutsuEffects;

    void Start()
    {
        InitializeEffects();
        Connect();
        StartCoroutine(ChakraRegen());
    }

    private void InitializeEffects()
    {
        jutsuEffects = new Dictionary<string, ParticleSystem>
        {
            { "Fireball Jutsu", fireballEffect },
            { "Lightning Jutsu", lightningEffect },
            { "Water Dragon", waterDragonEffect },
            { "Shadow Clone", shadowCloneEffect },
            { "Fire Tornado", fireTornadoEffect },
            { "Storm Dragon", stormDragonEffect }
        };

        if (fireballEffect == null) fireballEffect = CreateDefaultEffect("Fireball", Color.red);
        if (lightningEffect == null) lightningEffect = CreateDefaultEffect("Lightning", Color.yellow);
        if (waterDragonEffect == null) waterDragonEffect = CreateDefaultEffect("WaterDragon", Color.blue);
        if (shadowCloneEffect == null) shadowCloneEffect = CreateDefaultEffect("ShadowClone", Color.gray);
        if (fireTornadoEffect == null) fireTornadoEffect = CreateDefaultEffect("FireTornado", new Color(1f, 0.5f, 0f));
        if (stormDragonEffect == null) stormDragonEffect = CreateDefaultEffect("StormDragon", new Color(0.3f, 0.3f, 0.8f));
    }

    private ParticleSystem CreateDefaultEffect(string name, Color color)
    {
        GameObject obj = new GameObject(name + "Effect");
        obj.transform.SetParent(transform);
        ParticleSystem ps = obj.AddComponent<ParticleSystem>();
        
        var main = ps.main;
        main.startColor = color;
        main.startSize = 0.5f;
        main.startLifetime = 2f;
        main.startSpeed = 5f;
        main.maxParticles = 100;

        var emission = ps.emission;
        emission.rateOverTime = 50;

        var shape = ps.shape;
        shape.shapeType = ParticleSystemShapeType.Sphere;

        var renderer = obj.GetComponent<ParticleSystemRenderer>();
        renderer.material = new Material(Shader.Find("Particles/Standard Unlit"));

        ps.Stop();
        return ps;
    }

    private void Connect()
    {
        try
        {
            ws = new WebSocket(wsUrl);
            ws.OnOpen += OnOpen;
            ws.OnMessage += OnMessage;
            ws.OnError += OnError;
            ws.OnClose += OnClose;
            ws.Connect();
        }
        catch (Exception e)
        {
            Debug.LogError($"WebSocket connection error: {e.Message}");
            if (autoReconnect) StartCoroutine(Reconnect());
        }
    }

    private void OnOpen(object sender, EventArgs e)
    {
        isConnected = true;
        UpdateStatus("Connected");
        Debug.Log("WebSocket connected");
    }

    private void OnMessage(object sender, MessageEventArgs e)
    {
        try
        {
            string json = e.Data;
            Debug.Log($"Received: {json}");
            
            var data = JsonUtility.FromJson<JutsuData>(json);
            if (data != null && !string.IsNullOrEmpty(data.jutsu))
            {
                ExecuteJutsu(data.jutsu, data.sequence);
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"Parse error: {ex.Message}");
        }
    }

    private void OnError(object sender, ErrorEventArgs e)
    {
        Debug.LogError($"WebSocket error: {e.Message}");
        UpdateStatus($"Error: {e.Message}");
    }

    private void OnClose(object sender, CloseEventArgs e)
    {
        isConnected = false;
        UpdateStatus("Disconnected");
        Debug.Log($"WebSocket closed: {e.Reason}");
        
        if (autoReconnect) StartCoroutine(Reconnect());
    }

    private IEnumerator Reconnect()
    {
        yield return new WaitForSeconds(reconnectInterval);
        UpdateStatus("Reconnecting...");
        Connect();
    }

    private void ExecuteJutsu(string jutsuName, string[] sequence)
    {
        Debug.Log($"Executing: {jutsuName}");
        UpdateStatus($"JUTSU: {jutsuName}");

        if (jutsuEffects.TryGetValue(jutsuName, out ParticleSystem effect))
        {
            if (effect != null)
            {
                effect.Play();
                StartCoroutine(StopEffectAfterDelay(effect, 3f));
            }
        }

        float chakraCost = GetChakraCost(jutsuName);
        currentChakra = Mathf.Max(0, currentChakra - chakraCost);
        UpdateChakraBar();
    }

    private float GetChakraCost(string jutsuName)
    {
        switch (jutsuName)
        {
            case "Fireball Jutsu": return 30f;
            case "Lightning Jutsu": return 25f;
            case "Water Dragon": return 35f;
            case "Shadow Clone": return 50f;
            case "Fire Tornado": return 60f;
            case "Storm Dragon": return 70f;
            default: return 20f;
        }
    }

    private IEnumerator StopEffectAfterDelay(ParticleSystem effect, float delay)
    {
        yield return new WaitForSeconds(delay);
        effect.Stop();
    }

    private IEnumerator ChakraRegen()
    {
        while (true)
        {
            yield return new WaitForSeconds(1f);
            if (currentChakra < maxChakra)
            {
                currentChakra = Mathf.Min(maxChakra, currentChakra + chakraRegenRate);
                UpdateChakraBar();
            }
        }
    }

    private void UpdateStatus(string message)
    {
        if (statusText != null)
        {
            statusText.text = message;
        }
    }

    private void UpdateChakraBar()
    {
        if (chakraBar != null)
        {
            chakraBar.fillAmount = currentChakra / maxChakra;
        }
    }

    void OnDestroy()
    {
        if (ws != null)
        {
            ws.Close();
        }
    }

    [Serializable]
    private class JutsuData
    {
        public string jutsu;
        public string[] sequence;
    }
}
